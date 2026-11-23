"""Central model factory used by shared training and evaluation code."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn

from wood_defect.models.vgg11_bn import MODEL_NAME, build_vgg11_bn
from wood_defect.models.resnet18 import MODEL_NAME as RESNET18_NAME, build_resnet18

ModelBuilder = Callable[..., nn.Module]

_MODEL_BUILDERS: dict[str, ModelBuilder] = {
    MODEL_NAME: build_vgg11_bn,
    RESNET18_NAME: build_resnet18,
}


def available_models() -> tuple[str, ...]:
    """Return registered model identifiers in deterministic order."""

    return tuple(sorted(_MODEL_BUILDERS))


def build_model(model_name: str, **kwargs: Any) -> nn.Module:
    """Build a registered classifier by its stable identifier."""

    try:
        builder = _MODEL_BUILDERS[model_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model {model_name!r}; available models: {available_models()}"
        ) from exc
    return builder(**kwargs)
