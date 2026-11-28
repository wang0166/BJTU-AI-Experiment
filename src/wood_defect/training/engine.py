"""AMP training and validation primitives."""

from __future__ import annotations

import math
import random
import time
from typing import Iterable

import numpy as np
import torch
from torch import nn

from .metrics import classification_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    name = config["optimizer"].lower()
    kwargs = {"lr": config["learning_rate"], "weight_decay": config["weight_decay"]}
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=config["momentum"], **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    raise ValueError("optimizer must be sgd or adamw")


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    start = time.perf_counter()
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(inputs)
                loss = criterion(logits, labels)
            if training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        loss_sum += float(loss.detach()) * labels.size(0)
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    metrics = classification_metrics(targets, predictions)
    metrics.update(
        {
            "loss": loss_sum / len(targets),
            "samples": len(targets),
            "duration_seconds": time.perf_counter() - start,
        }
    )
    return metrics
