"""Compare completed VGG11-BN and ResNet18 runs under one protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(directory: Path):
    config = read_json(directory / "config.json")
    result = read_json(directory / "result.json")
    validation = read_json(directory / "best_validation.json")
    profile = read_json(directory / "inference_profile.json")
    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if result["status"] != "completed" or result["test_status"] != "held_out":
        raise ValueError(f"Expected a completed run with the test set held out: {directory}")
    best = max(history, key=lambda row: float(row["valid_macro_f1"]))
    if (
        len(history) != result["last_epoch"]
        or int(best["epoch"]) != result["best_epoch"]
        or float(best["valid_macro_f1"]) != validation["macro_f1"]
        or float(best["valid_accuracy"]) != validation["accuracy"]
    ):
        raise ValueError(f"History, selected epoch, and validation metrics disagree: {directory}")
    if profile["checkpoint"] != result["best_checkpoint"]:
        raise ValueError(f"Inference profile is not from the best checkpoint: {directory}")
    return config, result, validation, profile, history


def compare_runs(vgg_path: Path, resnet_path: Path, output: Path) -> None:
    records = []
    curves = []
    reference_protocol = None
    for name, path in (("vgg11_bn", vgg_path), ("resnet18", resnet_path)):
        config, result, validation, profile, history = read_run(path)
        model = config.pop("model")
        if model["model_name"] != name:
            raise ValueError(f"Expected {name} in {path}")
        config.pop("experiment_id")
        protocol = {
            "training_config": config,
            "initialization": model["weights"],
            "dataset_sha256": result["dataset_sha256"],
            "hardware": result["device_name"],
            "amp_active": result["amp_active"],
            "profile_protocol": {
                key: profile[key]
                for key in ("split", "batch_size", "precision", "device", "warmup", "repetitions")
            },
        }
        if reference_protocol is None:
            reference_protocol = protocol
        elif protocol != reference_protocol:
            difference = [key for key in protocol if protocol[key] != reference_protocol[key]]
            raise ValueError(f"Runs used different comparison protocols: {', '.join(difference)}")

        elapsed = 0.0
        seconds_to_best = None
        for row in history:
            elapsed += float(row["train_seconds"]) + float(row["valid_seconds"])
            if int(row["epoch"]) == result["best_epoch"]:
                seconds_to_best = elapsed
            curves.append({"model_name": name, "elapsed_epoch_seconds": elapsed, **row})
        records.append({
            "model_name": name,
            "experiment_id": result["experiment_id"],
            "source_run": path.name,
            "accuracy": validation["accuracy"],
            "macro_f1": validation["macro_f1"],
            "best_epoch": result["best_epoch"],
            "last_epoch": result["last_epoch"],
            "stop_reason": result["stop_reason"],
            "seconds_to_best_epoch": seconds_to_best,
            "training_seconds": result["training_seconds"],
            "parameter_count": result["parameter_count"],
            "peak_gpu_memory_mib": result["peak_gpu_memory_mib"],
            "mean_inference_ms": profile["mean_inference_ms"],
            "per_class": validation["per_class"],
        })

    output.mkdir(parents=True, exist_ok=False)
    rows = [{key: value for key, value in row.items() if key != "per_class"} for row in records]
    for filename, data in (("baseline_comparison.csv", rows), ("baseline_curves.csv", curves)):
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    report = {
        "test_status": "held_out",
        "selection_metric": "macro_f1",
        "elapsed_time_scope": "Sum of training and validation durations through the best epoch",
        "shared_protocol": reference_protocol,
        "models": records,
    }
    (output / "baseline_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vgg", type=Path)
    parser.add_argument("resnet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare_runs(args.vgg, args.resnet, args.output)


if __name__ == "__main__":
    main()
