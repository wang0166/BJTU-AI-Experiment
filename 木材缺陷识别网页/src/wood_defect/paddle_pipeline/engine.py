"""Paddle training, validation and restartable native checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import paddle
from paddle.nn import functional as F

from .data import Crops, digest, load_manifest, loader
from .metrics import summarize
from .models import build_model, parameter_count

ROOT = Path(__file__).resolve().parents[3]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text("utf-8"))


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_native(path, value):
    tmp = path.with_name(path.name + ".tmp")
    paddle.save(value, str(tmp))
    tmp.replace(path)


def source_version():
    files = [
        *sorted(Path(__file__).parent.glob("*.py")),
        ROOT / "scripts/train_paddle.py",
    ]
    hashes = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_text("utf-8").encode()).hexdigest()
        for path in files
    }
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    return {"git_commit": head or None, "source_sha256": canonical_hash(hashes), "files": hashes}


def configure_device(device):
    if device.startswith("gpu") and not paddle.is_compiled_with_cuda():
        raise RuntimeError("Install the Paddle GPU distribution for a GPU run")
    return paddle.set_device(device)


def device_info(device):
    gpu = device.startswith("gpu")
    return {
        "framework": "paddlepaddle",
        "framework_version": paddle.__version__,
        "device": device,
        "device_name": paddle.device.cuda.get_device_name() if gpu else "CPU",
        "cuda_version": paddle.version.cuda() if gpu else None,
    }


def learning_rate(epoch_index, epochs, warmup, base_lr):
    if epoch_index < warmup:
        return base_lr * (epoch_index + 1) / warmup
    progress = (epoch_index - warmup) / max(1, epochs - warmup - 1)
    return base_lr * (1 + math.cos(math.pi * progress)) / 2


def make_optimizer(model, settings):
    kwargs = {"learning_rate": settings["lr"], "parameters": model.parameters()}
    if settings["name"] == "sgd":
        return paddle.optimizer.Momentum(
            **kwargs, momentum=settings["momentum"],
            weight_decay=paddle.regularizer.L2Decay(settings["weight_decay"]),
        )
    if settings["name"] == "adamw":
        beta1, beta2 = settings.get("betas", (0.9, 0.999))
        return paddle.optimizer.AdamW(
            **kwargs, beta1=beta1, beta2=beta2, weight_decay=settings["weight_decay"],
        )
    raise ValueError(f"Unsupported optimizer: {settings['name']}")


def loss_terms(logits, labels, weights, smoothing):
    # Weighted smoothing follows the original hard-label CrossEntropyLoss reduction.
    n = logits.shape[1]
    probabilities = F.one_hot(labels, n).astype("float32")
    probabilities = probabilities * (1 - smoothing) + smoothing / n
    denom = paddle.full([], labels.shape[0], dtype="float32")
    if weights is not None:
        probabilities = probabilities * weights
        denom = paddle.gather(weights, labels).sum()
    numerator = -(probabilities * F.log_softmax(logits.astype("float32"), axis=-1)).sum()
    return numerator, denom


def run_epoch(model, batches, names, *, amp=False, optimizer=None, scaler=None,
              weights=None, smoothing=0.0, collect=False):
    training = optimizer is not None
    model.train() if training else model.eval()
    start = time.perf_counter()
    losses, totals, truths, guesses, confidences = [], [], [], [], []
    with nullcontext() if training else paddle.no_grad():
        for images, labels in batches:
            labels = labels.reshape([-1]).astype("int64")
            with paddle.amp.auto_cast(enable=amp, level="O1"):
                logits = model(images)
            numerator, denominator = loss_terms(logits, labels, weights, smoothing)
            if training:
                loss = numerator / denominator
                if amp:
                    scaled = scaler.scale(loss)
                    scaled.backward()
                    scaler.minimize(optimizer, scaled)
                else:
                    loss.backward()
                    optimizer.step()
                optimizer.clear_grad()
            detached = logits.detach()
            predictions = detached.argmax(axis=1)
            losses.append(numerator.detach())
            totals.append(denominator.detach())
            truths.append(labels)
            guesses.append(predictions)
            if collect:
                confidences.append(F.softmax(detached.astype("float32"), axis=1).max(axis=1))

    truth = paddle.concat(truths).numpy().tolist()
    prediction = paddle.concat(guesses).numpy().tolist()
    summary = summarize(truth, prediction, names)
    loss = (paddle.stack(losses).sum() / paddle.stack(totals).sum()).item()
    if not math.isfinite(loss):
        raise RuntimeError("Epoch returned non-finite loss")
    summary.update(loss=loss, seconds=time.perf_counter() - start)
    if collect:
        summary["predictions"] = list(zip(truth, prediction, paddle.concat(confidences).numpy().tolist(), strict=True))
    return summary


def dataset_path(config):
    return (ROOT / config["dataset"]).resolve()


def restore_model(config, checkpoint):
    if Path(checkpoint).suffix != ".pdparams":
        raise ValueError("Expected a native .pdparams checkpoint")
    model = build_model(config["model"])
    state = paddle.load(str(checkpoint))
    template = model.state_dict()
    if set(state) != set(template):
        raise ValueError("Checkpoint keys differ from the requested model")
    if any(tuple(state[key].shape) != tuple(val.shape) for key, val in template.items()):
        raise ValueError("Checkpoint parameter shape differs from the requested model")
    model.set_state_dict(state)
    model.eval()
    return model


def fit(config, output, *, device, resume=False, sample_limit=None, pause_after=None):
    if config["framework"] != "paddlepaddle" or config["framework_version"] != paddle.__version__:
        raise ValueError("Run requires the pinned PaddlePaddle version in the configuration")
    if config["input_size"] != [3, 224, 224] or config["selection_metric"] != "macro_f1":
        raise ValueError("Invalid input shape or validation selection metric")
    configure_device(device)
    paddle.seed(config["seed"])
    amp = config["amp"] and device.startswith("gpu")
    dataset = dataset_path(config)
    names, splits, fingerprints = load_manifest(dataset)
    if sample_limit is None and (not device.startswith("gpu") or not amp):
        raise ValueError("Formal runs require CUDA AMP O1. Use --sample-limit for CPU smoke runs.")
    train_rows = splits["train"] if sample_limit is None else splits["train"][:sample_limit]
    valid_rows = splits["valid"] if sample_limit is None else splits["valid"][:sample_limit]
    train = Crops(dataset, train_rows, config, training=True)
    valid = Crops(dataset, valid_rows, config)
    train_loader = loader(train, config, training=True)
    valid_loader = loader(valid, config)
    counts = np.bincount([int(row["class_id"]) for row in splits["train"]], minlength=8)
    strategy = config["imbalance_strategy"]
    if strategy not in {"none", "inverse_frequency_weighted_cross_entropy"}:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")
    weights = paddle.to_tensor(len(splits["train"]) / (8 * counts), dtype="float32") if strategy != "none" else None
    model = build_model(config["model"])
    optimizer = make_optimizer(model, config["optimizer"])
    scaler = paddle.amp.GradScaler(enable=amp, init_loss_scaling=1024)

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=resume)
    snapshot = output / "resume.pdstate"
    metadata = {
        **device_info(device), **source_version(),
        "experiment_id": config["experiment_id"], "config_sha256": canonical_hash(config),
        "dataset_version": dataset.name, "dataset_sha256": fingerprints, "test_status": "held_out",
        "seed": config["seed"], "amp_active": amp, "amp_level": "O1" if amp else None,
        "parameter_count": parameter_count(model), "train_samples": len(train), "validation_samples": len(valid),
        "phase": "smoke" if sample_limit else "validation",
    }
    history, best, best_epoch, elapsed, peak = [], None, 0, 0.0, None
    if resume:
        original = json_read(output / "run_metadata.json")
        if original != metadata or json_read(output / "config.json") != config:
            raise ValueError("Resume requires identical configuration, data, device and source")
        state = paddle.load(str(snapshot))
        if state.get("framework") != "paddlepaddle":
            raise ValueError("Resume requires a native Paddle checkpoint")
        model.set_state_dict(state["model"])
        # Paddle optimizer accumulators are named after the runtime parameters.
        for parameter, old_name in zip(model.parameters(), state["parameter_names"], strict=True):
            if parameter.name != old_name:
                raise ValueError("Paddle parameter names changed; resume in a fresh Python process")
        optimizer.set_state_dict(state["optimizer"])
        if amp:
            scaler.load_state_dict(state["scaler"])
        history, best, best_epoch, elapsed, peak = (
            state[key] for key in ("history", "best", "best_epoch", "elapsed", "peak")
        )
    else:
        write_json(output / "config.json", config)
        write_json(output / "run_metadata.json", metadata)
    started = time.perf_counter()
    if device.startswith("gpu"):
        paddle.device.cuda.reset_max_memory_allocated()

    def publish(completed):
        last = history[-1]["epoch"]
        write_csv(output / "history.csv", history)
        write_json(output / "best_validation.json", best)
        result = {
            **metadata, "status": "completed" if completed else "running",
            "last_epoch": last, "best_epoch": best_epoch, "training_seconds": elapsed,
            "peak_gpu_memory_mib": peak, "validation_accuracy": best["accuracy"],
            "validation_macro_f1": best["macro_f1"], "best_checkpoint": "best.pdparams",
            "last_checkpoint": "last.pdparams",
            "stop_reason": ("epoch_budget" if last >= config["epochs"] else "early_stopping") if completed else None,
        }
        if completed:
            tmp = output / "best.pdparams.tmp"
            shutil.copyfile(output / f"best_epoch_{best_epoch}.pdparams", tmp)
            tmp.replace(output / "best.pdparams")
            save_native(output / "last.pdparams", model.state_dict())
            result["best_checkpoint_sha256"] = digest(output / "best.pdparams")
        write_json(output / "result.json", result)
        return result

    initial_elapsed = elapsed
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if best_epoch and epoch - 1 - best_epoch >= config["patience"]:
            break
        train.epoch = epoch
        paddle.seed(config["seed"] + epoch)
        lr = learning_rate(epoch - 1, config["epochs"], config["scheduler"]["warmup_epochs"], config["optimizer"]["lr"])
        optimizer.set_lr(lr)
        train_metrics = run_epoch(
            model, train_loader, names, amp=amp, optimizer=optimizer, scaler=scaler,
            weights=weights, smoothing=config.get("label_smoothing", 0.0),
        )
        valid_metrics = run_epoch(model, valid_loader, names, amp=amp)
        old_best = best_epoch
        if best is None or valid_metrics["macro_f1"] > best["macro_f1"]:
            best, best_epoch = valid_metrics, epoch
            save_native(output / f"best_epoch_{best_epoch}.pdparams", model.state_dict())
        row = {"epoch": epoch, "learning_rate": lr}
        for name, scores in (("train", train_metrics), ("valid", valid_metrics)):
            row.update({f"{name}_{key}": scores[key] for key in ("loss", "accuracy", "macro_f1", "seconds")})
        history.append(row)
        if device.startswith("gpu"):
            peak = max(peak or 0, paddle.device.cuda.max_memory_allocated() / 1024**2)
        elapsed = initial_elapsed + time.perf_counter() - started
        save_native(snapshot, {
            "framework": "paddlepaddle", "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "parameter_names": [p.name for p in model.parameters()], "scaler": scaler.state_dict() if amp else {},
            "history": history, "best": best, "best_epoch": best_epoch, "elapsed": elapsed, "peak": peak,
        })
        if old_best and old_best != best_epoch:
            (output / f"best_epoch_{old_best}.pdparams").unlink(missing_ok=True)
        publish(False)
        print(f"{config['experiment_id']} epoch {epoch}/{config['epochs']} "
              f"train_loss={row['train_loss']:.4f} valid_acc={row['valid_accuracy']:.4f} "
              f"valid_macro_f1={row['valid_macro_f1']:.4f} seconds={row['train_seconds'] + row['valid_seconds']:.1f}",
              flush=True)
        if pause_after == epoch and epoch < config["epochs"] and epoch - best_epoch < config["patience"]:
            return json_read(output / "result.json")
    return publish(True)
