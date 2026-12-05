"""Strict, metadata-driven model checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from wood_defect.models.factory import build_model
from wood_defect.models.vgg11_bn import VGG11BNConfig, get_model_config as get_vgg_config, set_model_config as set_vgg_config
from wood_defect.models.resnet18 import ResNet18Config, get_model_config as get_resnet_config, set_model_config as set_resnet_config

CHECKPOINT_FORMAT_VERSION = 1


def save_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    training_state: Mapping[str, Any] | None = None,
) -> Path:
    """Save a state dict and all metadata needed for strict reconstruction."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        config = get_vgg_config(model)
    except ValueError:
        config = get_resnet_config(model)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": config.to_dict(),
        "model_state_dict": model.state_dict(),
    }
    if training_state is not None:
        payload["training_state"] = dict(training_state)
    torch.save(payload, destination)
    return destination


def _validate_payload(payload: Any) -> tuple[VGG11BNConfig | ResNet18Config, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload must be a mapping")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported checkpoint format_version: "
            f"{payload.get('format_version')!r}"
        )
    if "model" not in payload or not isinstance(payload["model"], Mapping):
        raise ValueError("Checkpoint is missing model metadata")
    if "model_state_dict" not in payload or not isinstance(
        payload["model_state_dict"], Mapping
    ):
        raise ValueError("Checkpoint is missing model_state_dict")
    metadata = payload["model"]
    name = metadata.get("model_name")
    if name == "vgg11_bn":
        config = VGG11BNConfig.from_mapping(metadata)
    elif name == "resnet18":
        config = ResNet18Config.from_mapping(metadata)
    else:
        raise ValueError(f"Unsupported checkpoint model: {name!r}")
    return config, payload["model_state_dict"]


def load_model_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, VGG11BNConfig | ResNet18Config]:
    """Rebuild and strictly restore a model without downloading source weights."""

    payload = torch.load(path, map_location=map_location, weights_only=True)
    config, state_dict = _validate_payload(payload)

    # The checkpoint state contains every parameter. Re-downloading ImageNet weights
    # would be redundant and would make restoration depend on network access.
    kwargs = {"num_classes": config.num_classes, "weights": "none"}
    if isinstance(config, VGG11BNConfig):
        kwargs.update(head_type=config.head_type, dropout=config.dropout)
        model = build_model(config.model_name, **kwargs)
        set_vgg_config(model, config)
    else:
        model = build_model(config.model_name, weights="none", **config.builder_kwargs())
        set_resnet_config(model, config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint state is incompatible with metadata: {exc}") from exc
    model.to(map_location)
    return model, config
