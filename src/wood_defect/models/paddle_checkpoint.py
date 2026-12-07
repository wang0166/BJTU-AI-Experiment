"""Standalone Paddle model persistence for inference."""
from pathlib import Path

import paddle

from .paddle_vgg11_bn import VGG11BNConfig, build_vgg11_bn, get_model_config


def save_model_checkpoint(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(dict(format_version=1, model=get_model_config(model).to_dict(), state_dict=model.state_dict()), str(path))
    return path


def load_model_checkpoint(path: str | Path):
    payload = paddle.load(str(path))
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported Paddle checkpoint")
    config = VGG11BNConfig.from_mapping(payload["model"])
    model = build_vgg11_bn(num_classes=config.num_classes, weights=config.weights, head_type=config.head_type, dropout=config.dropout)
    expected = model.state_dict()
    saved = payload["state_dict"]
    if expected.keys() != saved.keys() or any(expected[key].shape != saved[key].shape for key in expected):
        raise ValueError("Checkpoint state incompatible with model")
    model.set_state_dict(saved)
    model.eval()
    return model, config
