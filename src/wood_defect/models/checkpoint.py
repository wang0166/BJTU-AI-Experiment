"""Strict, metadata-driven model checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from wood_defect.models.factory import build_model
from wood_defect.models.vgg11_bn import (
    VGG11BNConfig,
    get_model_config,
    set_model_config,
)

CHECKPOINT_FORMAT_VERSION = 1


def save_model_checkpoint(model: nn.Module, path: str | Path) -> Path:
    """Save a state dict and all metadata needed for strict reconstruction."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = get_model_config(model)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": config.to_dict(),
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, destination)
    return destination


def _validate_payload(payload: Any) -> tuple[VGG11BNConfig, Mapping[str, Any]]:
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
    return VGG11BNConfig.from_mapping(payload["model"]), payload["model_state_dict"]


def load_model_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, VGG11BNConfig]:
    """Rebuild and strictly restore a model without downloading source weights."""

    payload = torch.load(path, map_location=map_location, weights_only=True)
    config, state_dict = _validate_payload(payload)

    # The checkpoint state contains every parameter. Re-downloading ImageNet weights
    # would be redundant and would make restoration depend on network access.
    model = build_model(
        config.model_name,
        num_classes=config.num_classes,
        weights="none",
        head_type=config.head_type,
        dropout=config.dropout,
    )
    set_model_config(model, config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint state is incompatible with metadata: {exc}") from exc
    model.to(map_location)
    return model, config
