import pytest

pytest.importorskip("paddle")

from wood_defect.training.paddle_engine import classification_metrics, learning_rate


def test_metrics_perfect_predictions():
    values = list(range(8))
    result = classification_metrics(values, values)
    assert result["accuracy"] == 1
    assert result["macro_f1"] == 1
    assert sum(result["confusion_matrix"][i][i] for i in values) == 8


def test_metrics_reject_out_of_range_classes():
    with pytest.raises(ValueError):
        classification_metrics([0, 8], [0, 1])


def test_warmup_and_cosine_schedule():
    assert learning_rate(0.05, 1, 60, 3) == pytest.approx(0.05 / 3)
    assert learning_rate(0.05, 3, 60, 3) == pytest.approx(0.05)
    assert learning_rate(0.05, 60, 60, 3) == pytest.approx(0)
