from __future__ import annotations

import pytest
import torch

from wood_defect.training.data import compute_class_weights
from wood_defect.training.metrics import classification_metrics


def test_class_weights_are_inverse_frequency() -> None:
    targets = [0, 0, 1, 2, 3, 4, 5, 6, 7]
    weights = compute_class_weights(targets)
    assert weights.shape == (8,)
    assert weights[0] == pytest.approx(weights[1] / 2)


def test_metrics_perfect_predictions() -> None:
    targets = list(range(8))
    metrics = classification_metrics(targets, targets)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert torch.tensor(metrics["confusion_matrix"]).trace() == 8


def test_metrics_reject_out_of_range_classes() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        classification_metrics([0, 8], [0, 1])
