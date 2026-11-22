"""VGG11-BN model construction for wood-defect classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from torch import nn
from torchvision.models import VGG11_BN_Weights, vgg11_bn

MODEL_NAME = "vgg11_bn"
DEFAULT_NUM_CLASSES = 8
DEFAULT_INPUT_SIZE = (3, 224, 224)
SUPPORTED_HEAD_TYPES = frozenset({"standard", "gap"})
SUPPORTED_WEIGHT_SOURCES = frozenset({"none", "imagenet1k_v1"})


@dataclass(frozen=True)
class VGG11BNConfig:
    """Configuration required to rebuild an identical VGG11-BN model."""

    model_name: str = MODEL_NAME
    num_classes: int = DEFAULT_NUM_CLASSES
    weights: str = "none"
    head_type: str = "gap"
    input_size: tuple[int, int, int] = DEFAULT_INPUT_SIZE
    dropout: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        return data

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "VGG11BNConfig":
        required = {
            "model_name",
            "num_classes",
            "weights",
            "head_type",
            "input_size",
            "dropout",
        }
        missing = required.difference(data)
        if missing:
            raise ValueError(f"Checkpoint model metadata is missing: {sorted(missing)}")

        input_size = data["input_size"]
        if not isinstance(input_size, (list, tuple)) or len(input_size) != 3:
            raise ValueError("Checkpoint input_size must contain [channels, height, width]")

        config = cls(
            model_name=str(data["model_name"]),
            num_classes=data["num_classes"],
            weights=str(data["weights"]),
            head_type=str(data["head_type"]),
            input_size=tuple(input_size),
            dropout=data["dropout"],
        )
        _validate_config(config)
        return config


def _validate_config(config: VGG11BNConfig) -> None:
    if config.model_name != MODEL_NAME:
        raise ValueError(
            f"Expected model_name={MODEL_NAME!r}, got {config.model_name!r}"
        )
    if isinstance(config.num_classes, bool) or not isinstance(config.num_classes, int):
        raise TypeError("num_classes must be an integer")
    if config.num_classes <= 0:
        raise ValueError("num_classes must be greater than zero")
    if config.weights not in SUPPORTED_WEIGHT_SOURCES:
        raise ValueError(
            f"weights must be one of {sorted(SUPPORTED_WEIGHT_SOURCES)}, "
            f"got {config.weights!r}"
        )
    if config.head_type not in SUPPORTED_HEAD_TYPES:
        raise ValueError(
            f"head_type must be one of {sorted(SUPPORTED_HEAD_TYPES)}, "
            f"got {config.head_type!r}"
        )
    if config.input_size != DEFAULT_INPUT_SIZE:
        raise ValueError(f"input_size must be {DEFAULT_INPUT_SIZE}")
    if isinstance(config.dropout, bool) or not isinstance(config.dropout, (int, float)):
        raise TypeError("dropout must be a number")
    if not 0.0 <= float(config.dropout) < 1.0:
        raise ValueError("dropout must be in the range [0, 1)")


def _resolve_weights(source: str) -> VGG11_BN_Weights | None:
    if source == "none":
        return None
    if source == "imagenet1k_v1":
        return VGG11_BN_Weights.IMAGENET1K_V1
    raise AssertionError(f"Unvalidated weight source: {source}")


def _initialize_linear(layer: nn.Linear) -> None:
    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def build_vgg11_bn(
    *,
    num_classes: int = DEFAULT_NUM_CLASSES,
    weights: str = "none",
    head_type: str = "gap",
    dropout: float = 0.5,
) -> nn.Module:
    """Build an independent VGG11-BN classifier.

    Args:
        num_classes: Number of output logits. Defaults to the project's 8 classes.
        weights: ``"none"`` or ``"imagenet1k_v1"``.
        head_type: ``"standard"`` for the classic 4096-wide head, or ``"gap"``
            for the compact global-average-pooling head.
        dropout: Dropout probability used by the selected classification head.
    """

    config = VGG11BNConfig(
        num_classes=num_classes,
        weights=weights,
        head_type=head_type,
        dropout=float(dropout) if isinstance(dropout, (int, float)) else dropout,
    )
    _validate_config(config)

    model = vgg11_bn(weights=_resolve_weights(config.weights), dropout=config.dropout)

    if config.head_type == "standard":
        output_layer = nn.Linear(model.classifier[-1].in_features, config.num_classes)
        _initialize_linear(output_layer)
        model.classifier[-1] = output_layer
    else:
        output_layer = nn.Linear(512, config.num_classes)
        _initialize_linear(output_layer)
        model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=config.dropout),
            output_layer,
        )

    model.wood_defect_config = config
    return model


def get_model_config(model: nn.Module) -> VGG11BNConfig:
    """Return validated rebuild metadata attached by :func:`build_vgg11_bn`."""

    config = getattr(model, "wood_defect_config", None)
    if not isinstance(config, VGG11BNConfig):
        raise ValueError("Model does not contain VGG11-BN rebuild metadata")
    _validate_config(config)
    return config


def set_model_config(model: nn.Module, config: VGG11BNConfig) -> None:
    """Attach validated configuration after state-dict reconstruction."""

    _validate_config(config)
    model.wood_defect_config = config
