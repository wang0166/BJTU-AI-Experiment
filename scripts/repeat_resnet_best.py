"""Repeat the best completed ResNet18 configuration with independent seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

from run_resnet_experiments import ROOT, read_json, write_registry


def completed_result(directory, fingerprints=None):
    result = read_json(directory / "result.json")
    if result["status"] != "completed" or result["test_status"] != "held_out":
        raise ValueError(f"Expected a completed validation-only run: {directory}")
    if fingerprints is not None and result["dataset_sha256"] != fingerprints:
        raise ValueError(f"Dataset manifest or class mapping changed: {directory}")
    if not (directory / result["best_checkpoint"]).is_file():
        raise ValueError(f"Missing best checkpoint: {directory}")
    return result


def select_candidate(baseline, experiments):
    reference = completed_result(baseline)
    matrix = read_json(ROOT / "configs/resnet18_experiments.json")
    expected_ids = {entry["id"] for entry in matrix}
    with (experiments / "experiment_registry.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected_ids) or {row["experiment_id"] for row in rows} != expected_ids:
        raise ValueError("The experiment registry must contain all eight trial IDs")
    if any(row["status"] != "completed" for row in rows):
        raise ValueError("All eight trials must finish before selecting the best configuration")

    candidates = [(baseline, reference)]
    for row in rows:
        directory = experiments / row["experiment_id"]
        result = completed_result(directory, reference["dataset_sha256"])
        if float(row["validation_macro_f1"]) != result["validation_macro_f1"]:
            raise ValueError(f"Registry Macro-F1 differs from the original result: {directory}")
        candidates.append((directory, result))
    return max(candidates, key=lambda item: (
        item[1]["validation_macro_f1"], item[1]["validation_accuracy"]
    ))


def save_frozen_json(path, payload):
    if path.exists() and read_json(path) != payload:
        raise ValueError(f"Existing recorded configuration differs: {path}")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/resnet18_baseline")
    parser.add_argument("--experiments", type=Path, default=ROOT / "runs/resnet18_experiments")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/resnet18_seed_repeats")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261123, 20261124, 20261125])
    args = parser.parse_args()
    selected_dir, selected_result = select_candidate(args.baseline, args.experiments)
    selected_config = read_json(selected_dir / "config.json")
    original_seed = selected_config["seed"]
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds) or original_seed in args.seeds:
        parser.error("Use at least three distinct seeds separate from the selection run")

    output = args.output.resolve()
    config_dir = output / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    selection = {
        "selection_metric": "validation_macro_f1",
        "tie_breaker": "validation_accuracy",
        "selected_experiment": selected_result["experiment_id"],
        "selected_validation_macro_f1": selected_result["validation_macro_f1"],
        "selected_validation_accuracy": selected_result["validation_accuracy"],
        "dataset_sha256": selected_result["dataset_sha256"],
        "seeds": args.seeds,
        "config": selected_config,
    }
    save_frozen_json(output / "selected_config.json", selection)
    rows = []
    for seed in args.seeds:
        trial_id = f"{selected_config['experiment_id']}_seed_{seed}"
        config = {**selected_config, "seed": seed, "experiment_id": trial_id}
        config_path = config_dir / f"{trial_id}.json"
        save_frozen_json(config_path, config)
        trial = output / trial_id
        if not trial.exists():
            print(f"Training {trial_id}", flush=True)
            command = [
                sys.executable, "-u", str(ROOT / "scripts/train_classifier.py"),
                "--config", str(config_path), "--output", str(trial),
            ]
            with (output / f"{trial_id}.console.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = completed_result(trial, selected_result["dataset_sha256"])
        if read_json(trial / "config.json") != config:
            raise ValueError(f"Saved run configuration differs: {trial}")
        rows.append({
            "experiment_id": trial_id,
            "seed": seed,
            "validation_accuracy": result["validation_accuracy"],
            "validation_macro_f1": result["validation_macro_f1"],
            "best_epoch": result["best_epoch"],
            "last_epoch": result["last_epoch"],
            "training_seconds": result["training_seconds"],
            "peak_gpu_memory_mib": result["peak_gpu_memory_mib"],
            "checkpoint": f"{trial_id}/{result['best_checkpoint']}",
        })
        write_registry(output, rows)
        print(f"{trial_id}: validation Macro-F1 {result['validation_macro_f1']:.4f}", flush=True)
    summary = {"selection": selection, "test_status": "held_out", "runs": rows}
    for metric in ("validation_accuracy", "validation_macro_f1"):
        values = [row[metric] for row in rows]
        summary[metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
    save_frozen_json(output / "seed_summary.json", summary)


if __name__ == "__main__":
    main()
