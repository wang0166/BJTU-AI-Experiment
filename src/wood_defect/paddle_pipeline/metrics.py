"""Fixed-class multiclass metrics, with a confusion matrix in truth/prediction order."""

from __future__ import annotations

import numpy as np


def summarize(targets, predictions, names):
    n = len(names)
    truth = np.asarray(targets, dtype=np.int64)
    predicted = np.asarray(predictions, dtype=np.int64)
    if truth.shape != predicted.shape or not truth.size:
        raise ValueError("Targets and predictions must have equal nonzero length")
    if np.any((truth < 0) | (truth >= n) | (predicted < 0) | (predicted >= n)):
        raise ValueError("Class ID outside the frozen class mapping")
    matrix = np.bincount(truth * n + predicted, minlength=n*n).reshape(n, n)
    tp, support, guesses = matrix.diagonal(), matrix.sum(axis=1), matrix.sum(axis=0)
    precision = tp / np.maximum(1, guesses)
    recall = tp / np.maximum(1, support)
    f1 = 2 * tp / np.maximum(1, support + guesses)
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "per_class": [
            {"class_id": i, "class_name": name, "support": int(support[i]),
             "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(names)
        ],
        "confusion_matrix": matrix.tolist(),
    }
