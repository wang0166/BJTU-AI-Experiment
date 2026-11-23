from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from torch import nn

from wood_defect.models import (
    available_models,
    build_model,
    build_vgg11_bn,
    get_model_config,
    load_model_checkpoint,
    save_model_checkpoint,
)


def test_feature_extractor_matches_classic_vgg11_bn_sequence() -> None:
    model = build_vgg11_bn()
    layers = list(model.features.children())
    convolutions = [layer for layer in layers if isinstance(layer, nn.Conv2d)]
    pools = [layer for layer in layers if isinstance(layer, nn.MaxPool2d)]

    assert [layer.out_channels for layer in convolutions] == [
        64,
        128,
        256,
        256,
        512,
        512,
        512,
        512,
    ]
    assert len(pools) == 5

    for index, layer in enumerate(layers):
        if isinstance(layer, nn.Conv2d):
            assert isinstance(layers[index + 1], nn.BatchNorm2d)
            assert isinstance(layers[index + 2], nn.ReLU)


def test_factory_builds_default_eight_class_model() -> None:
    model = build_model("vgg11_bn")
    config = get_model_config(model)

    assert "vgg11_bn" in available_models()
    assert config.num_classes == 8
    assert config.input_size == (3, 224, 224)
    assert model.classifier[-1].out_features == 8


def test_builder_accepts_custom_class_count() -> None:
    model = build_vgg11_bn(num_classes=5)
    assert get_model_config(model).num_classes == 5
    assert model.classifier[-1].out_features == 5


@pytest.mark.parametrize("num_classes", [0, -1, True, 1.5])
def test_builder_rejects_invalid_class_count(num_classes: object) -> None:
    expected = TypeError if isinstance(num_classes, bool | float) else ValueError
    with pytest.raises(expected):
        build_vgg11_bn(num_classes=num_classes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"head_type": "wide"}, ValueError),
        ({"weights": "latest"}, ValueError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": "0.5"}, TypeError),
    ],
)
def test_builder_rejects_invalid_configuration(
    kwargs: dict[str, object], expected: type[Exception]
) -> None:
    with pytest.raises(expected):
        build_vgg11_bn(**kwargs)  # type: ignore[arg-type]


def test_factory_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("unregistered_classifier")


def test_standard_head_preserves_classic_dimensions() -> None:
    model = build_vgg11_bn(head_type="standard", num_classes=8)
    config = get_model_config(model)

    assert model.avgpool.output_size == (7, 7)
    assert isinstance(model.classifier, nn.Sequential)
    assert model.classifier[0].in_features == 512 * 7 * 7
    assert model.classifier[0].out_features == 4096
    assert model.classifier[3].in_features == 4096
    assert model.classifier[3].out_features == 4096
    assert model.classifier[6].in_features == 4096
    assert model.classifier[6].out_features == 8
    assert config.head_type == "standard"
    del model
    gc.collect()


def test_gap_head_uses_global_pool_and_compact_classifier() -> None:
    model = build_vgg11_bn(head_type="gap", num_classes=8, dropout=0.25)
    config = get_model_config(model)

    assert model.avgpool.output_size == (1, 1)
    assert isinstance(model.classifier[0], nn.Flatten)
    assert isinstance(model.classifier[1], nn.Dropout)
    assert model.classifier[1].p == pytest.approx(0.25)
    assert model.classifier[2].in_features == 512
    assert model.classifier[2].out_features == 8
    assert config.head_type == "gap"
    assert config.dropout == pytest.approx(0.25)


def test_forward_returns_finite_eight_class_logits() -> None:
    torch.manual_seed(17)
    model = build_vgg11_bn()
    model.eval()
    inputs = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():
        logits = model(inputs)

    assert logits.shape == (2, 8)
    assert torch.isfinite(logits).all()
    assert not torch.allclose(logits.softmax(dim=1), logits)


def test_single_batch_training_produces_gradients_and_updates_parameters() -> None:
    torch.manual_seed(23)
    model = build_vgg11_bn()
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([0, 7])
    tracked = model.classifier[-1].weight
    before = tracked.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss()(model(inputs), labels)
    loss.backward()

    assert torch.isfinite(loss)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

    optimizer.step()
    assert not torch.equal(before, tracked.detach())


def test_checkpoint_round_trip_preserves_eval_logits(tmp_path: Path) -> None:
    torch.manual_seed(29)
    model = build_vgg11_bn(num_classes=8, head_type="gap", dropout=0.2)
    model.eval()
    inputs = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        expected = model(inputs)

    checkpoint = save_model_checkpoint(model, tmp_path / "vgg11_bn.pt")
    restored, config = load_model_checkpoint(checkpoint)
    restored.eval()
    with torch.inference_mode():
        actual = restored(inputs)

    assert config == get_model_config(model)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_checkpoint_rejects_incompatible_state_dict(tmp_path: Path) -> None:
    model = build_vgg11_bn()
    checkpoint = save_model_checkpoint(model, tmp_path / "valid.pt")
    payload = torch.load(checkpoint, weights_only=True)
    payload["model_state_dict"].pop("features.0.weight")
    damaged = tmp_path / "damaged.pt"
    torch.save(payload, damaged)

    with pytest.raises(ValueError, match="incompatible"):
        load_model_checkpoint(damaged)


def test_checkpoint_rejects_missing_metadata(tmp_path: Path) -> None:
    path = tmp_path / "missing-metadata.pt"
    torch.save(
        {
            "format_version": 1,
            "model": {"model_name": "vgg11_bn"},
            "model_state_dict": {},
        },
        path,
    )

    with pytest.raises(ValueError, match="metadata is missing"):
        load_model_checkpoint(path)
