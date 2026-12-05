"""Independent ResNet18 classifier for wood-defect classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.resnet import BasicBlock

MODEL_NAME = "resnet18"
DEFAULT_NUM_CLASSES = 8
DEFAULT_INPUT_SIZE = (3, 224, 224)


@dataclass(frozen=True)
class ResNet18Config:
    model_name: str = MODEL_NAME
    num_classes: int = DEFAULT_NUM_CLASSES
    weights: str = "none"
    input_size: tuple[int, int, int] = DEFAULT_INPUT_SIZE
    base_width: int = 64
    stage_count: int = 4
    activation: str = "relu"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["input_size"] = list(self.input_size)
        return result

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ResNet18Config":
        required = {"model_name", "num_classes", "weights", "input_size"}
        missing = required.difference(data)
        if missing:
            raise ValueError(f"Checkpoint model metadata is missing: {sorted(missing)}")
        size = data["input_size"]
        if not isinstance(size, (list, tuple)) or len(size) != 3:
            raise ValueError("input_size must contain [channels, height, width]")
        config = cls(
            model_name=str(data["model_name"]),
            num_classes=data["num_classes"],
            weights=str(data["weights"]),
            input_size=tuple(size),
            base_width=data.get("base_width", 64),
            stage_count=data.get("stage_count", 4),
            activation=data.get("activation", "relu"),
        )
        _validate_config(config)
        return config

    def builder_kwargs(self) -> dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "base_width": self.base_width,
            "stage_count": self.stage_count,
            "activation": self.activation,
        }


def _validate_config(config: ResNet18Config) -> None:
    if config.model_name != MODEL_NAME:
        raise ValueError(f"model_name must be {MODEL_NAME!r}")
    if isinstance(config.num_classes, bool) or not isinstance(config.num_classes, int):
        raise TypeError("num_classes must be an integer")
    if config.num_classes <= 0:
        raise ValueError("num_classes must be greater than zero")
    if config.weights not in {"none", "imagenet1k_v1"}:
        raise ValueError("weights must be 'none' or 'imagenet1k_v1'")
    if config.input_size != DEFAULT_INPUT_SIZE:
        raise ValueError(f"input_size must be {DEFAULT_INPUT_SIZE}")
    if type(config.base_width) is not int or config.base_width < 1:
        raise ValueError("base_width must be a positive integer")
    if type(config.stage_count) is not int or not 1 <= config.stage_count <= 5:
        raise ValueError("stage_count must be an integer between 1 and 5")
    if config.activation not in {"relu", "gelu", "silu"}:
        raise ValueError("activation must be 'relu', 'gelu', or 'silu'")
    if config.weights != "none" and (config.base_width, config.stage_count) != (64, 4):
        raise ValueError("ImageNet weights require the standard stage count and width")


class ScaledResNet(nn.Module):
    """BasicBlock ResNet with two blocks per stage and a configurable channel count."""

    def __init__(self, config: ResNet18Config) -> None:
        super().__init__()
        width = config.base_width
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        stages = []
        incoming = width
        for index in range(config.stage_count):
            channels = width * (2**index)
            stride = 1 if index == 0 else 2
            downsample = None
            if stride != 1 or incoming != channels:
                downsample = nn.Sequential(
                    nn.Conv2d(incoming, channels, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(channels),
                )
            stages.append(nn.Sequential(
                BasicBlock(incoming, channels, stride=stride, downsample=downsample),
                BasicBlock(channels, channels),
            ))
            incoming = channels
        self.stages = nn.Sequential(*stages)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(incoming, config.num_classes)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images):
        features = self.stages(self.stem(images))
        return self.fc(self.avgpool(features).flatten(1))


def _replace_relu(model: nn.Module, activation: type[nn.Module]) -> None:
    for name, child in model.named_children():
        if isinstance(child, nn.ReLU):
            setattr(model, name, activation())
        else:
            _replace_relu(child, activation)


def build_resnet18(
    *,
    num_classes: int = DEFAULT_NUM_CLASSES,
    weights: str = "none",
    base_width: int = 64,
    stage_count: int = 4,
    activation: str = "relu",
) -> nn.Module:
    """Build a standalone eight-class ResNet18; no other classifier is invoked."""
    config = ResNet18Config(
        num_classes=num_classes,
        weights=weights,
        base_width=base_width,
        stage_count=stage_count,
        activation=activation,
    )
    _validate_config(config)
    source = ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet1k_v1" else None
    if (base_width, stage_count) != (64, 4):
        model = ScaledResNet(config)
    elif source is None:
        model = resnet18(weights=None, num_classes=num_classes)
    else:
        model = resnet18(weights=source)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    if activation != "relu":
        _replace_relu(model, {"gelu": nn.GELU, "silu": nn.SiLU}[activation])
    model.wood_defect_config = config
    return model


def get_model_config(model: nn.Module) -> ResNet18Config:
    config = getattr(model, "wood_defect_config", None)
    if not isinstance(config, ResNet18Config):
        raise ValueError("Model does not contain ResNet18 rebuild metadata")
    _validate_config(config)
    return config


def set_model_config(model: nn.Module, config: ResNet18Config) -> None:
    _validate_config(config)
    model.wood_defect_config = config
