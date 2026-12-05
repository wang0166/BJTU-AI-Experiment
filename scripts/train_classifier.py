"""Train a wood defect classifier against the frozen train and valid splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from wood_defect.models import build_model, save_model_checkpoint


class DefectCrops(Dataset):
    def __init__(self, root, split, transform):
        self.transform = transform
        self.samples = []
        with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == split:
                    path = (root / row["crop_path"]).resolve()
                    if not path.is_relative_to(root / split):
                        raise ValueError(f"Crop outside its split: {path}")
                    self.samples.append((path, int(row["class_id"])))
        if not self.samples:
            raise ValueError(f"No crops for {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def read_splits(root, config):
    mapping = json.loads((root / "class_mapping.json").read_text(encoding="utf-8"))
    names = [row["name"] for row in sorted(mapping["classes"], key=lambda row: row["id"])]
    if sorted(row["id"] for row in mapping["classes"]) != list(range(config["model"]["num_classes"])):
        raise ValueError("Class mapping does not match model outputs")

    with (root / "group_split.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assignment = {row["source_group"]: row["split"] for row in rows}
    if len(assignment) != len(rows):
        raise ValueError("A source group has multiple assignments")
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in {"train", "valid"}:
                continue
            label = int(row["class_id"])
            if (
                assignment.get(row["source_group"]) != row["split"]
                or not 0 <= label < len(names)
                or names[label] != row["class_name"]
            ):
                raise ValueError(f"Manifest and frozen assignment disagree: {row['crop_path']}")

    norm = transforms.Normalize(**config["normalization"])
    augmentation = config["augmentation"]
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(augmentation["horizontal_flip"]),
        transforms.RandomRotation(augmentation["rotation_degrees"]),
        transforms.ColorJitter(**augmentation["color_jitter"]),
        transforms.ToTensor(),
        norm,
    ])
    valid_transform = transforms.Compose([transforms.ToTensor(), norm])
    return (
        names,
        DefectCrops(root, "train", train_transform),
        DefectCrops(root, "valid", valid_transform),
    )


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config, shuffle, seed, device):
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=config["workers"] > 0,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=seed_worker,
    )


def lr_factor(epoch_index, epochs, warmup):
    if epoch_index < warmup:
        return (epoch_index + 1) / warmup
    progress = (epoch_index - warmup) / max(1, epochs - warmup - 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def summarize(matrix, names):
    correct = matrix.diag().double()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)
    precision = correct / predicted.clamp_min(1)
    recall = correct / support.clamp_min(1)
    f1 = 2 * correct / (support + predicted).clamp_min(1)
    return {
        "accuracy": (correct.sum() / matrix.sum()).item(),
        "macro_f1": f1.mean().item(),
        "per_class": [
            {
                "class_id": i,
                "class_name": name,
                "precision": precision[i].item(),
                "recall": recall[i].item(),
                "f1": f1[i].item(),
                "support": support[i].item(),
            }
            for i, name in enumerate(names)
        ],
        "confusion_matrix": matrix.tolist(),
    }


def run_epoch(model, loader, criterion, names, device, amp, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    class_count = len(names)
    prediction_bins = []
    loss_total = torch.zeros((), device=device)
    loss_weight = torch.zeros((), device=device)
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            denominator = criterion.weight[labels].sum() if criterion.weight is not None else labels.numel()
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                batch_loss = criterion(logits, labels)
                loss = batch_loss / denominator
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_total += batch_loss.detach()
            loss_weight += denominator
            prediction_bins.append(labels * class_count + logits.detach().argmax(dim=1))

    matrix = torch.bincount(
        torch.cat(prediction_bins).cpu(), minlength=class_count**2
    ).reshape(class_count, class_count)
    result = summarize(matrix, names)
    result["loss"] = (loss_total / loss_weight).item()
    if not math.isfinite(result["loss"]):
        raise RuntimeError("Encountered non-finite epoch loss")
    result["seconds"] = time.perf_counter() - start
    return result


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(model, target, training_state=None):
    temporary = target.with_suffix(".tmp")
    save_model_checkpoint(model, temporary, training_state=training_state)
    temporary.replace(target)


def write_curves(path, history):
    colors = ("#2361b3", "#c44e32")
    labels = ("Train", "Validation")
    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="300" viewBox="0 0 960 300">',
        '<rect width="960" height="300" fill="white"/>',
        '<g font-family="sans-serif" font-size="13">',
    ]
    for panel, (metric, title) in enumerate(
        (("loss", "Cross entropy"), ("accuracy", "Top-1 accuracy"), ("macro_f1", "Macro-F1"))
    ):
        left, top, width, height = 48 + 320 * panel, 48, 250, 188
        keys = (f"train_{metric}", f"valid_{metric}")
        limit = max(0.01, max(row[key] for row in history for key in keys)) if panel == 0 else 1.0
        content.append(f'<text x="{left}" y="26" font-weight="bold">{title}</text>')
        for tick in range(5):
            y = top + height * (1 - tick / 4)
            content.append(f'<path d="M {left} {y} h {width}" stroke="#ddd"/>')
            content.append(f'<text x="{left - 6}" y="{y + 4}" text-anchor="end">{limit * tick / 4:.2f}</text>')
        for key, color in zip(keys, colors):
            coords = [
                (left + index * width / max(1, len(history) - 1), top + height * (1 - row[key] / limit))
                for index, row in enumerate(history)
            ]
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            content.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            if len(coords) == 1:
                content.append(f'<circle cx="{coords[0][0]}" cy="{coords[0][1]}" r="3" fill="{color}"/>')
        content.append(f'<text x="{left}" y="256">Epoch 1</text>')
        if len(history) > 1:
            content.append(f'<text x="{left + width}" y="256" text-anchor="end">{len(history)}</text>')
    for i, (label, color) in enumerate(zip(labels, colors)):
        x = 374 + i * 100
        content.append(f'<path d="M {x} 278 h 20" stroke="{color}" stroke-width="2"/>')
        content.append(f'<text x="{x + 26}" y="282">{label}</text>')
    path.write_text("\n".join([*content, "</g></svg>"]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/resnet18_baseline.json")
    parser.add_argument("--model-config", type=Path, help="Use another model with the same training protocol")
    parser.add_argument("--experiment-id", help="Identifier for the new run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model_config:
        if not args.experiment_id:
            parser.error("--model-config requires a new --experiment-id")
        model_config = json.loads(args.model_config.read_text(encoding="utf-8"))
        if model_config.pop("input_size", config["input_size"]) != config["input_size"]:
            parser.error("The model input size must match the shared training protocol")
        if model_config.get("weights") != config["model"]["weights"]:
            parser.error("The model initialization policy must match the shared training protocol")
        config["model"] = model_config
    if args.experiment_id:
        config["experiment_id"] = args.experiment_id
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run")
    amp = config["amp"] and device.type == "cuda"
    seed = config["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    dataset = (ROOT / config["dataset"]).resolve()
    names, train_set, valid_set = read_splits(dataset, config)
    train_loader = make_loader(train_set, config, True, seed, device)
    valid_loader = make_loader(valid_set, config, False, seed + 1, device)
    counts = torch.bincount(torch.tensor([label for _, label in train_set.samples]), minlength=len(names))
    if not torch.all(counts > 0):
        raise ValueError("Training must cover the entire class mapping")
    weights = len(train_set) / (len(names) * counts.float())
    train_criterion = nn.CrossEntropyLoss(weight=weights.to(device), reduction="sum")
    valid_criterion = nn.CrossEntropyLoss(reduction="sum")
    model = build_model(**config["model"]).to(device)
    opt = config["optimizer"]
    if opt["name"] == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=opt["lr"], momentum=opt["momentum"], weight_decay=opt["weight_decay"]
        )
    elif opt["name"] == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=opt["lr"], betas=tuple(opt["betas"]), weight_decay=opt["weight_decay"]
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt['name']}")
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024)

    output = (args.output or ROOT / "runs" / config["experiment_id"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    date = datetime.now(timezone.utc).isoformat()
    metadata = {
        "status": "running",
        "experiment_id": config["experiment_id"],
        "started_utc": date,
        "dataset_version": dataset.name,
        "dataset_sha256": {
            filename: hashlib.sha256((dataset / filename).read_bytes()).hexdigest()
            for filename in ("manifest.csv", "group_split.csv", "class_mapping.json")
        },
        "test_status": "held_out",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_samples": len(train_set),
        "validation_samples": len(valid_set),
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
        "amp_active": amp,
    }
    write_json(output / "config.json", config)
    write_json(output / "result.json", metadata)
    print(f"{config['experiment_id']}: {len(train_set)} train / {len(valid_set)} valid on {metadata['device_name']}", flush=True)
    history = []
    best = {"macro_f1": -1.0}
    best_epoch = 0
    started = time.perf_counter()
    peak_memory = 0.0
    for epoch in range(1, config["epochs"] + 1):
        lr = opt["lr"] * lr_factor(epoch - 1, config["epochs"], config["scheduler"]["warmup_epochs"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train = run_epoch(model, train_loader, train_criterion, names, device, amp, optimizer, scaler)
        valid = run_epoch(model, valid_loader, valid_criterion, names, device, amp)
        if device.type == "cuda":
            peak_memory = max(peak_memory, torch.cuda.max_memory_allocated(device) / 1024**2)

        if valid["macro_f1"] > best["macro_f1"]:
            best, best_epoch = valid, epoch
            save_checkpoint(model, output / "best.pt")
            write_json(output / "best_validation.json", best)
        save_checkpoint(model, output / "last.pt", {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        })

        row = {"epoch": epoch, "learning_rate": lr}
        for split, result in (("train", train), ("valid", valid)):
            row.update({f"{split}_{key}": result[key] for key in ("loss", "accuracy", "macro_f1", "seconds")})
        history.append(row)
        with (output / "history.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        write_curves(output / "curves.svg", history)
        print(
            f"epoch {epoch:02d}/{config['epochs']} lr={lr:.6f} "
            f"train_loss={train['loss']:.4f} valid_loss={valid['loss']:.4f} "
            f"valid_accuracy={valid['accuracy']:.4f} valid_macro_f1={valid['macro_f1']:.4f} "
            f"seconds={train['seconds'] + valid['seconds']:.1f}",
            flush=True,
        )
        early_stopped = epoch - best_epoch >= config["patience"]
        completed = early_stopped or epoch == config["epochs"]
        metadata.update(
            status="completed" if completed else "running",
            stop_reason=("early_stopping" if early_stopped else "epoch_budget") if completed else None,
            last_epoch=epoch,
            best_epoch=best_epoch,
            validation_accuracy=best["accuracy"],
            validation_macro_f1=best["macro_f1"],
            training_seconds=time.perf_counter() - started,
            peak_gpu_memory_mib=peak_memory if device.type == "cuda" else None,
            best_checkpoint="best.pt",
            last_checkpoint="last.pt",
        )
        write_json(output / "result.json", metadata)
        if completed:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
