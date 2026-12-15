"""Supplementary uncertainty and paired comparison for the frozen test predictions.

This script only analyses the published per-image predictions. It does not train,
re-select, or re-run the official test. It writes a JSON supplement used by the
course report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "experiments_paddle/final_test"
OUTPUT = ROOT / "experiments_paddle/analysis_tables/report_uncertainty.json"
MODELS = ("resnet18", "vgg11_bn")
N_CLASSES = 8


def read_predictions(model: str) -> list[dict[str, str]]:
    with (TEST / model / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    index = y_true.astype(np.int64) * N_CLASSES + y_pred.astype(np.int64)
    matrix = np.bincount(index, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(true_positive), where=denominator > 0)
    accuracy = float(true_positive.sum() / support.sum())
    macro_f1 = float(f1.mean())
    return accuracy, macro_f1


def paired_bootstrap(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    groups: np.ndarray,
    *,
    by_group: bool,
    rng: np.random.Generator,
    iterations: int,
) -> dict:
    names = list(predictions)
    accuracy = {name: np.empty(iterations) for name in names}
    macro_f1 = {name: np.empty(iterations) for name in names}
    missing_class_replicates = {name: 0 for name in names}
    group_indices = [np.flatnonzero(groups == group) for group in sorted(set(groups.tolist()))]
    n_groups = len(group_indices)
    n = len(y_true)
    for iteration in range(iterations):
        if by_group:
            sampled_groups = rng.integers(0, n_groups, n_groups)
            index = np.concatenate([group_indices[group] for group in sampled_groups])
        else:
            index = rng.integers(0, n, n)
        true = y_true[index]
        for name in names:
            pred = predictions[name][index]
            accuracy[name][iteration], macro_f1[name][iteration] = metrics(true, pred)
            # A class with no test samples in a resampled data set contributes F1=0.
            if np.bincount(true, minlength=N_CLASSES).min() == 0:
                missing_class_replicates[name] += 1

    def summarize(values: np.ndarray) -> dict:
        return {
            "mean": float(values.mean()),
            "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        }

    result = {
        "iterations": iterations,
        "models": {},
        "differences_resnet18_minus_vgg11_bn": {},
        "missing_class_replicates": missing_class_replicates,
    }
    for name in names:
        result["models"][name] = {
            "accuracy": summarize(accuracy[name]),
            "macro_f1": summarize(macro_f1[name]),
        }
    for metric_name, values in (("accuracy", accuracy), ("macro_f1", macro_f1)):
        difference = values["resnet18"] - values["vgg11_bn"]
        result["differences_resnet18_minus_vgg11_bn"][metric_name] = summarize(difference)
    return result


def mcnemar_exact(resnet_only: int, vgg_only: int) -> float:
    discordant = resnet_only + vgg_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(resnet_only, vgg_only) + 1))
    return min(1.0, 2.0 * tail / (2 ** discordant))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rows = {model: read_predictions(model) for model in MODELS}
    paths = {model: [row["crop_path"] for row in rows[model]] for model in MODELS}
    if paths["resnet18"] != paths["vgg11_bn"]:
        raise ValueError("The two prediction files do not contain the same crops in the same order")
    if len(paths["resnet18"]) != 1370:
        raise ValueError(f"Expected 1370 test crops, found {len(paths['resnet18'])}")

    true = np.array([int(row["true_id"]) for row in rows["vgg11_bn"]], dtype=np.int64)
    if true.tolist() != [int(row["true_id"]) for row in rows["resnet18"]]:
        raise ValueError("The true labels differ between prediction files")
    predictions = {
        model: np.array([int(row["predicted_id"]) for row in rows[model]], dtype=np.int64)
        for model in MODELS
    }
    groups = np.array([row["source_group"] for row in rows["vgg11_bn"]])
    unique_groups = sorted(set(groups.tolist()))

    result: dict = {
        "description": "Supplementary uncertainty analysis of frozen test predictions; does not affect model selection.",
        "test_crops": len(true),
        "source_groups": len(unique_groups),
        "group_ids": unique_groups,
        "seed": args.seed,
        "metrics": {
            "resnet18": {},
            "vgg11_bn": {},
        },
    }

    for model in MODELS:
        result_json = json.loads((TEST / model / "test_result.json").read_text(encoding="utf-8"))
        accuracy, macro_f1 = metrics(true, predictions[model])
        if not math.isclose(accuracy, result_json["accuracy"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Accuracy mismatch for {model}")
        if not math.isclose(macro_f1, result_json["macro_f1"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Macro-F1 mismatch for {model}")
        result["metrics"][model] = {"accuracy": accuracy, "macro_f1": macro_f1}

    correct = {model: predictions[model] == true for model in MODELS}
    both_correct = int(np.sum(correct["resnet18"] & correct["vgg11_bn"]))
    resnet_only = int(np.sum(correct["resnet18"] & ~correct["vgg11_bn"]))
    vgg_only = int(np.sum(~correct["resnet18"] & correct["vgg11_bn"]))
    both_wrong = int(np.sum(~correct["resnet18"] & ~correct["vgg11_bn"]))
    result["paired_correctness"] = {
        "both_correct": both_correct,
        "resnet18_only_correct": resnet_only,
        "vgg11_bn_only_correct": vgg_only,
        "both_wrong": both_wrong,
        "mcnemar_exact_two_sided_p": mcnemar_exact(resnet_only, vgg_only),
    }

    result["image_bootstrap"] = paired_bootstrap(
        true, predictions, groups, by_group=False,
        rng=np.random.default_rng(args.seed), iterations=args.iterations,
    )
    result["source_group_cluster_bootstrap"] = paired_bootstrap(
        true, predictions, groups, by_group=True,
        rng=np.random.default_rng(args.seed + 1), iterations=args.iterations,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
