"""Paddle-native VGG11-BN with the project's GAP classifier."""
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import paddle
from paddle import nn


@dataclass(frozen=True)
class VGG11BNConfig:
    model_name: str = "vgg11_bn"
    num_classes: int = 8
    weights: str = "none"
    head_type: str = "gap"
    input_size: tuple[int, int, int] = (3, 224, 224)
    dropout: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["input_size"] = list(self.input_size)
        return result

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "VGG11BNConfig":
        required = set(cls.__dataclass_fields__)
        if required - data.keys():
            raise ValueError(f"Missing model metadata: {sorted(required - data.keys())}")
        result = cls(**{key: tuple(data[key]) if key == "input_size" else data[key] for key in required})
        validate_config(result)
        return result


def validate_config(config: VGG11BNConfig) -> None:
    if config.model_name != "vgg11_bn" or config.input_size != (3, 224, 224):
        raise ValueError("Invalid VGG11-BN metadata")
    if isinstance(config.num_classes, bool) or not isinstance(config.num_classes, int):
        raise TypeError("num_classes must be an integer")
    if config.num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if config.weights != "none":
        raise ValueError("Paddle formal training starts from native random initialization")
    if config.head_type != "gap":
        raise ValueError("Only the project's GAP head is supported")
    if isinstance(config.dropout, bool) or not isinstance(config.dropout, (int, float)):
        raise TypeError("dropout must be numeric")
    if not 0 <= config.dropout < 1:
        raise ValueError("dropout must be in [0, 1)")


class VGG11BN(nn.Layer):
    def __init__(self, config: VGG11BNConfig):
        super().__init__()
        validate_config(config)
        layers = []
        incoming = 3
        for channels in (64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"):
            if channels == "M":
                layers.append(nn.MaxPool2D(2, stride=2))
            else:
                layers.extend((nn.Conv2D(incoming, channels, 3, padding=1), nn.BatchNorm2D(channels), nn.ReLU()))
                incoming = channels
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2D((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(config.dropout), nn.Linear(512, config.num_classes))
        self.wood_defect_config = config

    def forward(self, inputs: paddle.Tensor) -> paddle.Tensor:
        return self.classifier(self.avgpool(self.features(inputs)))


def build_vgg11_bn(*, num_classes: int = 8, weights: str = "none", head_type: str = "gap", dropout: float = 0.5) -> VGG11BN:
    return VGG11BN(VGG11BNConfig(num_classes=num_classes, weights=weights, head_type=head_type, dropout=dropout))


def get_model_config(model: nn.Layer) -> VGG11BNConfig:
    config = getattr(model, "wood_defect_config", None)
    if not isinstance(config, VGG11BNConfig):
        raise ValueError("Model lacks VGG11-BN metadata")
    validate_config(config)
    return config
