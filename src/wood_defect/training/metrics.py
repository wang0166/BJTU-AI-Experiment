"""Dependency-free multiclass classification metrics."""

from __future__ import annotations

from typing import Sequence

import torch


def classification_metrics(
    targets: Sequence[int], predictions: Sequence[int], num_classes: int = 8
) -> dict:
    if len(targets) != len(predictions) or not targets:
        raise ValueError("targets and predictions must be non-empty and equally sized")
    target_tensor = torch.tensor(targets, dtype=torch.long)
    prediction_tensor = torch.tensor(predictions, dtype=torch.long)
    if target_tensor.min() < 0 or prediction_tensor.min() < 0:
        raise ValueError("class IDs must be non-negative")
    if target_tensor.max() >= num_classes or prediction_tensor.max() >= num_classes:
        raise ValueError("class ID exceeds num_classes")

    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for truth, predicted in zip(target_tensor, prediction_tensor, strict=True):
        confusion[truth, predicted] += 1

    per_class = []
    f1_values = []
    for class_id in range(num_classes):
        tp = int(confusion[class_id, class_id])
        fp = int(confusion[:, class_id].sum()) - tp
        fn = int(confusion[class_id, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class.append(
            {
                "class_id": class_id,
                "support": int(confusion[class_id, :].sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    accuracy = float((target_tensor == prediction_tensor).float().mean())
    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / num_classes,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }
