"""Materialize and run the ResNet18 controlled experiment matrix."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_config(baseline, experiment):
    config = deepcopy(baseline)
    config["experiment_id"] = experiment["id"]
    for section in ("model", "optimizer"):
        config[section].update(experiment.get(section, {}))
    if config["optimizer"]["name"] == "adamw":
        config["optimizer"].pop("momentum", None)
    return config


def write_registry(output, rows):
    target = output / "experiment_registry.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/resnet18_baseline")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/resnet18_experiments")
    parser.add_argument("--prepare", action="store_true", help="Write resolved configurations without training")
    args = parser.parse_args()
    baseline = read_json(args.baseline / "config.json")
    baseline_result = read_json(args.baseline / "result.json")
    if baseline_result["status"] != "completed" or baseline_result["test_status"] != "held_out":
        parser.error("The frozen validation-only baseline must be completed first")
    matrix = read_json(ROOT / "configs/resnet18_experiments.json")
    output = args.output.resolve()
    config_dir = output / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for experiment in matrix:
        trial_id = experiment["id"]
        config_path = config_dir / f"{trial_id}.json"
        config = experiment_config(baseline, experiment)
        serialized = json.dumps(config, indent=2) + "\n"
        if config_path.exists() and config_path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"Existing configuration differs: {config_path}")
        config_path.write_text(serialized, encoding="utf-8")
        if args.prepare:
            print(config_path)
            continue

        trial = output / trial_id
        result_path = trial / "result.json"
        if not trial.exists():
            command = [
                sys.executable, "-u", str(ROOT / "scripts/train_classifier.py"),
                "--config", str(config_path), "--output", str(trial),
            ]
            with (output / f"{trial_id}.console.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        result = read_json(result_path) if result_path.is_file() else {}
        complete = (
            result.get("status") == "completed"
            and result.get("dataset_sha256") == baseline_result["dataset_sha256"]
            and result.get("test_status") == "held_out"
            and read_json(trial / "config.json") == config
            and (trial / "best.pt").is_file()
        )
        if not complete:
            failures.append(trial_id)

        rows.append({
            "experiment_id": trial_id,
            "changed_factor": experiment["factor"],
            "status": "completed" if complete else "incomplete",
            "config": f"configs/{trial_id}.json",
            "seed": config["seed"],
            "best_epoch": result.get("best_epoch") if complete else None,
            "last_epoch": result.get("last_epoch") if complete else None,
            "validation_accuracy": result.get("validation_accuracy") if complete else None,
            "validation_macro_f1": result.get("validation_macro_f1") if complete else None,
            "parameter_count": result.get("parameter_count") if complete else None,
            "training_seconds": result.get("training_seconds") if complete else None,
            "peak_gpu_memory_mib": result.get("peak_gpu_memory_mib") if complete else None,
            "checkpoint": f"{trial_id}/best.pt" if complete else None,
        })
        write_registry(output, rows)
        print(f"{trial_id}: {rows[-1]['status']}", flush=True)
    if failures:
        raise RuntimeError(f"Incomplete trials retained for inspection: {', '.join(failures)}")


if __name__ == "__main__":
    main()
