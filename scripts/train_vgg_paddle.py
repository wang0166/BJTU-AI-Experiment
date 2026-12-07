"""Train VGG11-BN from scratch on the frozen dataset using PaddlePaddle."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import paddle

from wood_defect.models.paddle_vgg11_bn import build_vgg11_bn
from wood_defect.training.paddle_data import build_dataloaders, compute_class_weights
from wood_defect.training.paddle_engine import build_optimizer, learning_rate, run_epoch, seed_everything

FIELDS = ["epoch", "learning_rate", "train_loss", "train_accuracy", "train_macro_f1", "valid_loss", "valid_accuracy", "valid_macro_f1", "epoch_seconds"]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_history(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint(path, model, optimizer, scaler, epoch, config_hash):
    paddle.save(dict(format_version=1, framework="paddlepaddle", config_hash=config_hash, epoch=epoch,
                     model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                     scaler_state_dict=scaler.state_dict() if scaler else None), str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments" / "vgg_t05_unweighted_ce.json")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "processed" / "dataset-v1")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments_paddle")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if config["weights"] != "none" or config["head_type"] != "gap":
        raise ValueError("Formal Paddle VGG training requires weights=none and head_type=gap")
    if not json.loads((args.dataset_dir / "check_report.json").read_text(encoding="utf-8"))["ok"]:
        raise ValueError("Frozen dataset validation failed")
    run_dir = args.output_root / config["experiment_id"]
    if run_dir.exists() and not args.resume and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", {**config, "framework": "paddlepaddle", "framework_version": paddle.__version__, "config_sha256": config_hash})
    seed_everything(config["seed"])
    device = "gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu"
    paddle.set_device(device)
    train_loader, valid_loader, train_data, valid_data = build_dataloaders(args.dataset_dir, batch_size=config["batch_size"], augmentation=config["augmentation"], seed=config["seed"], num_workers=config["num_workers"])
    model = build_vgg11_bn(weights=config["weights"], head_type=config["head_type"], dropout=config["dropout"])
    optimizer = build_optimizer(model, config)
    weights = compute_class_weights(train_data.targets) if config["imbalance_strategy"] == "weighted_ce" else None
    if config["imbalance_strategy"] not in {"weighted_ce", "none"}:
        raise ValueError("Unsupported imbalance strategy")
    criterion = paddle.nn.CrossEntropyLoss(weight=weights, label_smoothing=config["label_smoothing"])
    use_amp = device.startswith("gpu")
    scaler = paddle.amp.GradScaler(init_loss_scaling=1024) if use_amp else None
    history = []
    start_epoch = 1
    best_f1, best_epoch = -1.0, 0
    if args.resume:
        saved = paddle.load(str(run_dir / "last.pdparams"))
        if saved["config_hash"] != config_hash:
            raise ValueError("Resume config hash differs")
        model.set_state_dict(saved["model_state_dict"])
        optimizer.set_state_dict(saved["optimizer_state_dict"])
        if scaler:
            scaler.set_state_dict(saved["scaler_state_dict"])
        with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = [{key: float(value) if key != "epoch" else int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        if not history or history[-1]["epoch"] != saved["epoch"]:
            raise ValueError("Checkpoint and history disagree")
        best = max(history, key=lambda row: row["valid_macro_f1"])
        best_f1, best_epoch = best["valid_macro_f1"], best["epoch"]
        start_epoch = saved["epoch"] + 1
    print(f"START {config['experiment_id']} {device} train={len(train_data)} valid={len(valid_data)}", flush=True)
    for epoch in range(start_epoch, config["epochs"] + 1):
        started = time.perf_counter()
        lr = learning_rate(config["learning_rate"], epoch, config["epochs"], config["warmup_epochs"])
        optimizer.set_lr(lr)
        train = run_epoch(model, train_loader, criterion, optimizer=optimizer, scaler=scaler, use_amp=use_amp)
        valid = run_epoch(model, valid_loader, criterion, use_amp=use_amp)
        row = dict(epoch=epoch, learning_rate=lr, train_loss=train["loss"], train_accuracy=train["accuracy"], train_macro_f1=train["macro_f1"], valid_loss=valid["loss"], valid_accuracy=valid["accuracy"], valid_macro_f1=valid["macro_f1"], epoch_seconds=time.perf_counter() - started)
        history.append(row)
        save_history(run_dir / "history.csv", history)
        checkpoint(run_dir / "last.pdparams", model, optimizer, scaler, epoch, config_hash)
        if valid["macro_f1"] > best_f1 + 1e-8:
            best_f1, best_epoch = valid["macro_f1"], epoch
            checkpoint(run_dir / "best.pdparams", model, optimizer, scaler, epoch, config_hash)
            save_json(run_dir / "best_validation.json", valid)
        print(f"EPOCH {epoch} lr={lr:.6g} val_acc={valid['accuracy']:.4f} val_macro_f1={valid['macro_f1']:.4f} best={best_f1:.4f}@{best_epoch}", flush=True)
        if epoch - best_epoch >= config["early_stopping_patience"]:
            break
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    best = json.loads((run_dir / "best_validation.json").read_text(encoding="utf-8"))
    best_path = run_dir / "best.pdparams"
    with best_path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    save_json(run_dir / "result.json", dict(status="complete", framework="paddlepaddle", framework_version=paddle.__version__, experiment_id=config["experiment_id"], config_sha256=config_hash, git_commit=commit, git_dirty=dirty, device=device, python=platform.python_version(), seed=config["seed"], train_samples=len(train_data), valid_samples=len(valid_data), best_epoch=best_epoch, stopping_epoch=history[-1]["epoch"], val_accuracy=best["accuracy"], val_macro_f1=best["macro_f1"], parameter_count=sum(int(p.numel()) for p in model.parameters()), checkpoint=str(best_path.relative_to(ROOT)).replace("\\", "/"), checkpoint_sha256=checkpoint_hash, test_status="not_evaluated"))


if __name__ == "__main__":
    main()
