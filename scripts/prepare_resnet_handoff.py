"""Verify member C's experiment evidence and export validation handoff files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import torch

from repeat_resnet_best import completed_result, select_candidate
from run_resnet_experiments import ROOT, read_json
from train_classifier import make_loader, read_splits, summarize, write_json

from wood_defect.models import load_model_checkpoint


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def check_run(directory, console, phase, fingerprints):
    result = completed_result(directory, fingerprints)
    config = read_json(directory / "config.json")
    history = read_csv(directory / "history.csv")
    validation = read_json(directory / "best_validation.json")
    last_epoch = result["last_epoch"]
    if [int(row["epoch"]) for row in history] != list(range(1, last_epoch + 1)):
        raise ValueError(f"Epoch history is incomplete: {directory}")
    best = max(history, key=lambda row: float(row["valid_macro_f1"]))
    if int(best["epoch"]) != result["best_epoch"]:
        raise ValueError(f"Selected epoch does not match history: {directory}")
    for metric in ("accuracy", "macro_f1"):
        values = (
            validation[metric],
            result[f"validation_{metric}"],
            float(best[f"valid_{metric}"]),
        )
        if len(set(values)) != 1 or not math.isfinite(values[0]):
            raise ValueError(f"Validation {metric} does not match history: {directory}")

    names = [row["class_name"] for row in validation["per_class"]]
    matrix = torch.tensor(validation["confusion_matrix"], dtype=torch.int64)
    if matrix.shape != (len(names), len(names)) or matrix.min().item() < 0:
        raise ValueError(f"Invalid validation confusion matrix: {directory}")
    if matrix.sum().item() != result["validation_samples"]:
        raise ValueError(f"Validation sample count disagrees with confusion matrix: {directory}")
    metrics = summarize(matrix, names)
    if any(metrics[key] != validation[key] for key in metrics):
        raise ValueError(f"Validation metrics disagree with confusion matrix: {directory}")

    best_checkpoint = directory / result["best_checkpoint"]
    model, metadata = load_model_checkpoint(best_checkpoint)
    if any(getattr(metadata, key) != value for key, value in config["model"].items()):
        raise ValueError(f"Checkpoint metadata disagrees with the model config: {directory}")
    if sum(p.numel() for p in model.parameters()) != result["parameter_count"]:
        raise ValueError(f"Checkpoint parameter count disagrees with result: {directory}")
    del model
    last_checkpoint = directory / result["last_checkpoint"]
    last = torch.load(last_checkpoint, map_location="cpu", weights_only=True)
    if last["training_state"]["epoch"] != last_epoch or not console.is_file():
        raise ValueError(f"Missing the last epoch state or console log: {directory}")

    return {
        "phase": phase,
        "experiment_id": result["experiment_id"],
        "seed": config["seed"],
        "best_epoch": result["best_epoch"],
        "last_epoch": last_epoch,
        "stop_reason": result["stop_reason"],
        "validation_accuracy": validation["accuracy"],
        "validation_macro_f1": validation["macro_f1"],
        "parameter_count": result["parameter_count"],
        "training_seconds": result["training_seconds"],
        "peak_gpu_memory_mib": result["peak_gpu_memory_mib"],
        "config": relative(directory / "config.json"),
        "result": relative(directory / "result.json"),
        "per_class_metrics_and_confusion_matrix": relative(directory / "best_validation.json"),
        "history": relative(directory / "history.csv"),
        "curves": relative(directory / "curves.svg"),
        "console_log": relative(console),
        "best_checkpoint": relative(best_checkpoint),
        "last_checkpoint": relative(last_checkpoint),
        "test_status": result["test_status"],
    }


def predictions_for_candidate(directory, dataset, config, device):
    names, _, valid = read_splits(dataset, config)
    loader = make_loader(valid, config, False, config["seed"] + 1, device)
    model, _ = load_model_checkpoint(directory / "best.pt", map_location=device)
    model.eval()
    amp = config["amp"] and device.type == "cuda"
    rows = [row for row in read_csv(dataset / "manifest.csv") if row["split"] == "valid"]
    output = []
    with torch.inference_mode():
        for images, labels in loader:
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                logits = model(images.to(device, non_blocking=True))
            confidence, guesses = logits.float().softmax(dim=1).max(dim=1)
            for truth, guess, probability in zip(labels.tolist(), guesses.tolist(), confidence.tolist()):
                source = rows[len(output)]
                if int(source["class_id"]) != truth:
                    raise ValueError("Prediction order disagrees with the frozen validation manifest")
                output.append({
                    "crop_path": source["crop_path"],
                    "source_group": source["source_group"],
                    "source_image": source["source_image"],
                    "true_id": truth,
                    "true_class": names[truth],
                    "predicted_id": guess,
                    "predicted_class": names[guess],
                    "confidence": probability,
                })
    pairs = torch.tensor([row["true_id"] * len(names) + row["predicted_id"] for row in output])
    matrix = torch.bincount(pairs, minlength=len(names)**2).reshape(len(names), len(names))
    saved = read_json(directory / "best_validation.json")["confusion_matrix"]
    if len(output) != len(rows) or matrix.tolist() != saved:
        raise ValueError("Restored candidate predictions disagree with the saved validation matrix")
    return model, names, matrix.tolist(), output


def representative_errors(rows, limit=24):
    errors = sorted(
        (row for row in rows if row["true_id"] != row["predicted_id"]),
        key=lambda row: row["confidence"],
        reverse=True,
    )
    sample = []
    seen = set()
    for row in errors:
        pair = (row["true_id"], row["predicted_id"])
        if pair not in seen:
            sample.append(row)
            seen.add(pair)
        if len(sample) == limit:
            break
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/member_c_handoff")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)

    runs = ROOT / "runs"
    baseline = runs / "resnet18_baseline"
    experiments = runs / "resnet18_experiments"
    repeats = runs / "resnet18_seed_repeats"
    candidate, candidate_result = select_candidate(baseline, experiments)
    device = torch.device(candidate_result["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required to reproduce the checkpoints' AMP validation results")
    candidate_profile = read_json(candidate / "inference_profile.json")
    if candidate_profile["checkpoint"] != candidate_result["best_checkpoint"]:
        raise ValueError("Inference profile did not use the selected checkpoint")
    seed_summary = read_json(repeats / "seed_summary.json")
    seed_runs = seed_summary["runs"]
    if (
        seed_summary["selection"]["selected_experiment"] != candidate_result["experiment_id"]
        or len({row["seed"] for row in seed_runs}) != len(seed_runs)
        or len(seed_runs) < 3
        or seed_summary["test_status"] != "held_out"
    ):
        raise ValueError("Seed results do not match the selected validation candidate")
    config = read_json(candidate / "config.json")
    dataset = ROOT / config["dataset"]
    fingerprints = candidate_result["dataset_sha256"]
    checked = {name: hashlib.sha256((dataset / name).read_bytes()).hexdigest() for name in fingerprints}
    if checked != fingerprints:
        raise ValueError("The current dataset metadata differs from the recorded runs")

    entries = [(baseline, runs / "resnet18_baseline.console.log", "baseline")]
    for root, phase in ((experiments, "controlled"), (repeats, "seed_repeat")):
        for row in read_csv(root / "experiment_registry.csv"):
            trial = row["experiment_id"]
            entries.append((root / trial, root / f"{trial}.console.log", phase))
    evidence = [check_run(path, log, phase, fingerprints) for path, log, phase in entries]
    repeated = [record for record in evidence if record["phase"] == "seed_repeat"]
    if [row["seed"] for row in repeated] != [row["seed"] for row in seed_runs]:
        raise ValueError("Seed runs disagree with the experiment registry")
    for metric in ("validation_accuracy", "validation_macro_f1"):
        values = [record[metric] for record in repeated]
        expected = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
        if expected != seed_summary[metric]:
            raise ValueError(f"Seed summary differs from original {metric} values")
    model, names, matrix, predictions = predictions_for_candidate(candidate, dataset, config, device)
    gradcam_layer = next(name for name, _ in reversed(list(model.named_modules())) if name.endswith(".conv2"))
    errors = representative_errors(predictions)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "member_d_experiment_evidence.csv", evidence)
    write_csv(output / "candidate_validation_predictions.csv", predictions)
    write_json(output / "candidate_validation_confusion.json", {
        "split": "valid",
        "experiment_id": candidate_result["experiment_id"],
        "class_names": names,
        "rows": "true labels",
        "columns": "predicted labels",
        "matrix": matrix,
    })
    if errors:
        write_csv(output / "candidate_validation_error_examples.csv", errors)
    write_json(output / "handoff_summary.json", {
        "dataset_version": dataset.name,
        "dataset_sha256": fingerprints,
        "validated_run_count": len(evidence),
        "member_c_tasks": {
            "2.4": "dataset split review passed",
            "4.3": "CUDA smoke test passed",
            "5.2": "ResNet18 baseline complete",
            "5.4": "local comparison complete; team review pending",
            "6.3": "eight controlled runs complete",
            "6.6": "three independent seed repeats complete",
            "8.7": "awaiting the report draft",
        },
        "test_status": "held_out",
        "candidate_status": "validation_candidate_for_team_review",
        "candidate_experiment": candidate_result["experiment_id"],
        "candidate_checkpoint": relative(candidate / "best.pt"),
        "candidate_checkpoint_sha256": hashlib.sha256((candidate / "best.pt").read_bytes()).hexdigest(),
        "candidate_gradcam_target": gradcam_layer,
        "candidate_validation_accuracy": candidate_result["validation_accuracy"],
        "candidate_validation_macro_f1": candidate_result["validation_macro_f1"],
        "candidate_inference_profile": relative(candidate / "inference_profile.json"),
        "validation_misclassifications": sum(row["true_id"] != row["predicted_id"] for row in predictions),
        "representative_error_selection": "Highest-confidence mistake per distinct class pair, up to 24 pairs",
        "dataset_review": "artifacts/member_c_dataset_review.json",
        "gpu_smoke_log": "artifacts/resnet_smoke_test.log",
        "baseline_comparison": "runs/baseline_comparison/baseline_comparison.csv",
        "seed_summary": relative(repeats / "seed_summary.json"),
        "pending_team_actions": [
            "B reviews the local VGG11-BN comparison against the official baseline.",
            "D confirms experiment IDs, freezes the deployment configuration, and evaluates the test split.",
            "E supplies analysis figures for review and F supplies the report draft for section 8.7.",
        ],
    })
    print(f"Verified {len(evidence)} run records and wrote handoff files to {output}")


if __name__ == "__main__":
    main()
