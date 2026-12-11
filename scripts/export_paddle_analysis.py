"""Export analysis CSVs from completed Paddle validation or frozen test runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_tables(root):
    scores, curves, classes = [], [], []
    for run in sorted(root.iterdir()):
        result_file = run / "result.json"
        if not result_file.is_file():
            continue
        result = read_json(result_file)
        if result.get("framework") != "paddlepaddle":
            raise ValueError(f"Non-Paddle result in {run}")
        if result["status"] != "completed" or result["phase"] != "validation":
            continue
        config = read_json(run / "config.json")
        metrics = read_json(run / "best_validation.json")
        history = read_csv(run / "history.csv")
        best = max(history, key=lambda row: float(row["valid_macro_f1"]))
        if (
            int(best["epoch"]) != result["best_epoch"]
            or float(best["valid_macro_f1"]) != metrics["macro_f1"]
            or metrics["macro_f1"] != result["validation_macro_f1"]
        ):
            raise ValueError(f"Mismatched validation evidence in {run}")
        key = {"experiment_id": result["experiment_id"], "model": config["model"]["model_name"],
               "framework": "paddlepaddle", "source_sha256": result["source_sha256"]}
        scores.append({
            **key, "factor": config["factor"], "counts_toward_15": int(config["counts_toward_15"]),
            **{name: result[name] for name in ("seed", "best_epoch", "last_epoch",
               "validation_accuracy", "validation_macro_f1", "parameter_count",
               "training_seconds", "peak_gpu_memory_mib")},
        })
        curves.extend({**key, **row} for row in history)
        classes.extend({**key, **row} for row in metrics["per_class"])
    if not scores or len({row["source_sha256"] for row in scores}) != 1:
        raise ValueError("Provide completed Paddle runs from one source revision")
    return {"validation_runs": scores, "validation_curves": curves, "validation_per_class": classes}


def final_tables(root):
    test = root / "final_test"
    attempt = read_json(test / "attempt.json")
    with (root / "final_freeze.json").open("rb") as stream:
        freeze_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if attempt["status"] != "completed" or attempt["freeze_sha256"] != freeze_sha:
        raise ValueError("Final test has not completed under the current freeze")
    scores, classes, confusion = [], [], []
    for row in read_json(root / "final_freeze.json")["models"]:
        model, run = row["model"], row["experiment_id"]
        metrics = read_json(test / model / "test_result.json")
        if (
            metrics["framework"] != "paddlepaddle" or metrics["split"] != "test"
            or metrics["checkpoint_sha256"] != row["checkpoint_sha256"]
        ):
            raise ValueError(f"Mismatched frozen test evidence for {model}")
        key = {"model": model, "experiment_id": run, "framework": "paddlepaddle"}
        scores.append({**key, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                       "mean_fp32_ms": metrics["latency"]["mean_ms"], "device": metrics["device_name"]})
        classes.extend({**key, **entry} for entry in metrics["per_class"])
        for true_id, counts in enumerate(metrics["confusion_matrix"]):
            for predicted_id, count in enumerate(counts):
                confusion.append({**key, "true_id": true_id, "predicted_id": predicted_id, "count": count})
    return {"test_models": scores, "test_per_class": classes, "test_confusion": confusion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "experiments_paddle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    tables = validation_tables(args.runs.resolve())
    if args.final:
        tables.update(final_tables(args.runs.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
