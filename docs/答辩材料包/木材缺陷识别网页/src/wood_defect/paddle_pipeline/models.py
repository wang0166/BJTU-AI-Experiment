"""VGG11-BN with GAP and BasicBlock ResNet architectures."""

from __future__ import annotations

import math

import paddle
from paddle import nn


def conv(in_channels, out_channels, kernel, *, stride=1, padding=0, bias=False):
    return nn.Conv2D(
        in_channels, out_channels, kernel, stride=stride, padding=padding,
        weight_attr=paddle.ParamAttr(initializer=nn.initializer.Normal(
            std=math.sqrt(2 / (out_channels * kernel * kernel))
        )),
        bias_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(0)) if bias else False,
    )


def bn(channels):
    return nn.BatchNorm2D(channels, momentum=0.9, epsilon=1e-5)


def activation(name):
    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.Silu}[name]()


class VGG11BN(nn.Layer):
    def __init__(self, num_classes=8, dropout=0.5):
        super().__init__()
        channels = 3
        layers = []
        for item in (64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"):
            if item == "M":
                layers.append(nn.MaxPool2D(2, stride=2))
            else:
                layers.extend((conv(channels, item, 3, padding=1, bias=True), bn(item), nn.ReLU()))
                channels = item
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2D(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(
            512, num_classes,
            weight_attr=paddle.ParamAttr(initializer=nn.initializer.Normal(std=0.01)),
            bias_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(0)),
        )

    def forward(self, x):
        x = self.avgpool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


class BasicBlock(nn.Layer):
    def __init__(self, in_channels, channels, stride, nonlinearity):
        super().__init__()
        self.conv1 = conv(in_channels, channels, 3, padding=1, stride=stride)
        self.bn1 = bn(channels)
        self.activation = activation(nonlinearity)
        self.conv2 = conv(channels, channels, 3, padding=1)
        self.bn2 = bn(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                conv(in_channels, channels, 1, stride=stride), bn(channels)
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.activation(self.bn1(self.conv1(x)))
        return self.activation(self.bn2(self.conv2(out)) + identity)


class ResNet18(nn.Layer):
    def __init__(self, num_classes=8, base_width=64, stage_count=4, activation_name="relu"):
        super().__init__()
        if not isinstance(base_width, int) or base_width < 1 or not 1 <= stage_count <= 5:
            raise ValueError("Invalid residual stage count or width")
        self.conv1 = conv(3, base_width, 7, padding=3, stride=2)
        self.bn1 = bn(base_width)
        self.activation = activation(activation_name)
        self.maxpool = nn.MaxPool2D(3, stride=2, padding=1)
        incoming = base_width
        stages = []
        for i in range(stage_count):
            width = base_width * 2**i
            stages.append(nn.Sequential(
                BasicBlock(incoming, width, 1 if i == 0 else 2, activation_name),
                BasicBlock(width, width, 1, activation_name),
            ))
            incoming = width
        self.stages = nn.LayerList(stages)
        self.avgpool = nn.AdaptiveAvgPool2D(1)
        bound = 1 / math.sqrt(incoming)
        self.fc = nn.Linear(
            incoming, num_classes,
            weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-bound, bound)),
            bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-bound, bound)),
        )

    def forward(self, x):
        x = self.maxpool(self.activation(self.bn1(self.conv1(x))))
        for stage in self.stages:
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


def build_model(config):
    if config.get("weights", "none") != "none" or config.get("num_classes", 8) != 8:
        raise ValueError("Formal Paddle experiments require random initialization and eight classes")
    if config["model_name"] == "vgg11_bn":
        if config.get("head_type", "gap") != "gap":
            raise ValueError("Formal VGG11-BN uses the GAP head")
        return VGG11BN(dropout=config.get("dropout", 0.5))
    if config["model_name"] == "resnet18":
        return ResNet18(
            base_width=config.get("base_width", 64),
            stage_count=config.get("stage_count", 4),
            activation_name=config.get("activation", "relu"),
        )
    raise ValueError(f"Unknown model: {config['model_name']}")


def parameter_count(model):
    return sum(math.prod(p.shape) for p in model.parameters() if not p.stop_gradient)
