"""Paddle training primitives with NumPy metrics."""
import math
import random
import time
from contextlib import nullcontext

import numpy as np
import paddle


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def learning_rate(base, epoch, epochs, warmup_epochs):
    index = epoch - 1
    if index < warmup_epochs:
        return base * (index + 1) / max(1, warmup_epochs)
    progress = (index - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))


def build_optimizer(model, config):
    common = dict(learning_rate=config["learning_rate"], parameters=model.parameters(), weight_decay=config["weight_decay"])
    if config["optimizer"] == "sgd":
        return paddle.optimizer.Momentum(momentum=config["momentum"], **common)
    if config["optimizer"] == "adamw":
        return paddle.optimizer.AdamW(**common)
    raise ValueError("optimizer must be sgd or adamw")


def classification_metrics(targets, predictions, num_classes=8):
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if len(targets) == 0 or len(targets) != len(predictions):
        raise ValueError("Targets and predictions must be equally sized and nonempty")
    if np.any(targets < 0) or np.any(predictions < 0) or np.any(targets >= num_classes) or np.any(predictions >= num_classes):
        raise ValueError("Class ID outside range")
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    per_class = []
    for i in range(num_classes):
        tp = int(confusion[i, i])
        support = int(confusion[i].sum())
        predicted = int(confusion[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(dict(class_id=i, support=support, precision=precision, recall=recall, f1=f1))
    return dict(accuracy=float(np.mean(targets == predictions)), macro_f1=float(np.mean([item["f1"] for item in per_class])), per_class=per_class, confusion_matrix=confusion.tolist())


def run_epoch(model, loader, criterion, *, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train() if training else model.eval()
    targets, predictions = [], []
    total_loss = 0.0
    started = time.perf_counter()
    with nullcontext() if training else paddle.no_grad():
        for inputs, labels in loader:
            labels = paddle.reshape(labels, [-1]).astype("int64")
            if training:
                optimizer.clear_grad()
            with paddle.amp.auto_cast(enable=use_amp, level="O1"):
                logits = model(inputs)
                loss = criterion(logits, labels)
            if training:
                if use_amp:
                    scaled = scaler.scale(loss)
                    scaled.backward()
                    scaler.minimize(optimizer, scaled)
                else:
                    loss.backward()
                    optimizer.step()
            batch_targets = labels.numpy().reshape(-1).tolist()
            targets.extend(batch_targets)
            predictions.extend(paddle.argmax(logits, axis=1).numpy().reshape(-1).tolist())
            total_loss += float(loss.numpy().item()) * len(batch_targets)
    metrics = classification_metrics(targets, predictions)
    metrics.update(loss=total_loss / len(targets), samples=len(targets), duration_seconds=time.perf_counter() - started)
    return metrics
