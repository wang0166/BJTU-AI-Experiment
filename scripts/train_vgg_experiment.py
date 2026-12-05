"""Run one registered VGG11-BN train/validation experiment."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wood_defect.models import build_vgg11_bn  # noqa: E402
from wood_defect.training.data import build_dataloaders, compute_class_weights  # noqa: E402
from wood_defect.training.engine import (  # noqa: E402
    build_optimizer,
    build_scheduler,
    run_epoch,
    seed_everything,
)

CLASS_NAMES = [
    "Crack", "Dead knot", "Knot missing", "Knot with crack",
    "Live Knot", "Marrow", "Quartzity", "Resin",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "processed" / "dataset-v1")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "experiments")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    required = {
        "experiment_id", "seed", "epochs", "early_stopping_patience", "warmup_epochs",
        "batch_size", "num_workers", "optimizer", "learning_rate", "momentum",
        "weight_decay", "augmentation", "imbalance_strategy", "label_smoothing",
        "weights", "head_type", "dropout",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"missing config keys: {sorted(missing)}")
    return config


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler, scaler, epoch: int, config: dict, metrics: dict) -> None:
    torch.save(
        {
            "format_version": 1,
            "experiment_id": config["experiment_id"],
            "config": config,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "validation": metrics,
        },
        path,
    )


def write_history(path: Path, rows: list[dict]) -> None:
    fields = [
        "epoch", "learning_rate", "train_loss", "train_accuracy", "train_macro_f1",
        "valid_loss", "valid_accuracy", "valid_macro_f1", "epoch_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    numeric_fields = {
        "learning_rate", "train_loss", "train_accuracy", "train_macro_f1",
        "valid_loss", "valid_accuracy", "valid_macro_f1", "epoch_seconds",
    }
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            parsed = {key: float(value) if key in numeric_fields else value for key, value in row.items()}
            parsed["epoch"] = int(row["epoch"])
            rows.append(parsed)
    return rows


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = args.output_root / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "config.json", config)

    check_report = json.loads((args.dataset_dir / "check_report.json").read_text(encoding="utf-8"))
    if not check_report.get("ok"):
        raise RuntimeError("dataset check_report.json is not accepted")

    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, valid_loader, train_dataset, valid_dataset = build_dataloaders(
        args.dataset_dir,
        batch_size=config["batch_size"],
        augmentation=config["augmentation"],
        seed=config["seed"],
        num_workers=config["num_workers"],
    )
    model = build_vgg11_bn(
        num_classes=8,
        weights=config["weights"],
        head_type=config["head_type"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config["epochs"], config["warmup_epochs"])
    class_weights = None
    if config["imbalance_strategy"] == "weighted_ce":
        class_weights = compute_class_weights(train_dataset.targets).to(device)
    elif config["imbalance_strategy"] != "none":
        raise ValueError("imbalance_strategy must be weighted_ce or none")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config["label_smoothing"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict] = []
    best_macro_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    if args.resume:
        checkpoint_path = run_dir / "last.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"cannot resume without {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if checkpoint.get("experiment_id") != config["experiment_id"]:
            raise ValueError("checkpoint experiment_id does not match the config")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        history = read_history(run_dir / "history.csv")
        if not history or history[-1]["epoch"] != int(checkpoint["epoch"]):
            raise ValueError("history.csv and last.pt disagree on the stopping epoch")
        best_row = max(history, key=lambda item: item["valid_macro_f1"])
        best_macro_f1 = float(best_row["valid_macro_f1"])
        best_epoch = int(best_row["epoch"])
        stale_epochs = int(checkpoint["epoch"]) - best_epoch
        start_epoch = int(checkpoint["epoch"]) + 1
        print(
            f"RESUME {config['experiment_id']} from_epoch={start_epoch} "
            f"best={best_macro_f1:.4f}@{best_epoch}",
            flush=True,
        )
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"START {config['experiment_id']} device={device} train={len(train_dataset)} valid={len(valid_dataset)}", flush=True)
    for epoch in range(start_epoch, config["epochs"] + 1):
        epoch_started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
        )
        with torch.inference_mode():
            valid_metrics = run_epoch(model, valid_loader, criterion, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_macro_f1": valid_metrics["macro_f1"],
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)
        write_history(run_dir / "history.csv", history)
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, config, valid_metrics)
        improved = valid_metrics["macro_f1"] > best_macro_f1 + 1e-8
        if improved:
            best_macro_f1 = valid_metrics["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, config, valid_metrics)
            atomic_json(run_dir / "best_validation.json", valid_metrics)
        else:
            stale_epochs += 1
        print(
            f"EPOCH {epoch:02d} lr={learning_rate:.6g} train_loss={train_metrics['loss']:.4f} "
            f"val_acc={valid_metrics['accuracy']:.4f} val_macro_f1={valid_metrics['macro_f1']:.4f} "
            f"best={best_macro_f1:.4f}@{best_epoch}",
            flush=True,
        )
        if stale_epochs >= config["early_stopping_patience"]:
            print(f"EARLY_STOP epoch={epoch}", flush=True)
            break

    best_validation = json.loads((run_dir / "best_validation.json").read_text(encoding="utf-8"))
    result = {
        "status": "complete",
        "experiment_id": config["experiment_id"],
        "model": "vgg11_bn",
        "initialization": config["weights"],
        "split_version": "dataset-v1-grouped",
        "input_size": 224,
        "optimizer": config["optimizer"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "epoch_budget": config["epochs"],
        "stopping_epoch": history[-1]["epoch"],
        "best_epoch": best_epoch,
        "augmentation": config["augmentation"],
        "label_smoothing": config["label_smoothing"],
        "imbalance_strategy": config["imbalance_strategy"],
        "seed": config["seed"],
        "val_accuracy": best_validation["accuracy"],
        "val_macro_f1": best_validation["macro_f1"],
        "per_class": [dict(item, class_name=CLASS_NAMES[item["class_id"]]) for item in best_validation["per_class"]],
        "confusion_matrix": best_validation["confusion_matrix"],
        "train_time_seconds": sum(float(row["epoch_seconds"]) for row in history),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": str((run_dir / "best.pt").relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "test_status": "not_evaluated",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    }
    atomic_json(run_dir / "result.json", result)
    print(f"COMPLETE {config['experiment_id']} val_acc={result['val_accuracy']:.4f} val_macro_f1={result['val_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
