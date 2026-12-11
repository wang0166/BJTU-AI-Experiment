"""Check CUDA and overfit a fixed batch of 16 train crops with each model."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import paddle

from wood_defect.paddle_pipeline.data import Crops, load_manifest
from wood_defect.paddle_pipeline.engine import configure_device, device_info, loss_terms
from wood_defect.paddle_pipeline.experiments import configurations
from wood_defect.paddle_pipeline.models import build_model


def main():
    paddle.utils.run_check()
    configure_device("gpu:0")
    if (paddle.ones([2, 2]) @ paddle.ones([2, 2])).mean().item() != 2:
        raise RuntimeError("CUDA matrix multiplication check failed")
    print(device_info("gpu:0"), flush=True)
    source = ROOT / "processed/dataset-v1"
    _, splits, _ = load_manifest(source)
    counts, selected = Counter(), []
    for row in splits["train"]:
        label = int(row["class_id"])
        if counts[label] < 2:
            selected.append(row)
            counts[label] += 1
        if len(selected) == 16:
            break
    for experiment in ("resnet18_baseline", "vgg_baseline"):
        config = configurations()[experiment]
        data = Crops(source, selected, config)
        images, labels = zip(*(data[i] for i in range(16)), strict=True)
        x, y = paddle.to_tensor(np.stack(images)), paddle.to_tensor(np.asarray(labels))
        paddle.seed(20261207)
        model = build_model(config["model"])
        opt = paddle.optimizer.Adam(learning_rate=0.001, parameters=model.parameters())
        scaler = paddle.amp.GradScaler(init_loss_scaling=1024)
        losses = []
        # Give VGG's eight BatchNorm layers time to converge on the fixed batch.
        for _ in range(100):
            with paddle.amp.auto_cast(level="O1"):
                logits = model(x)
            num, denom = loss_terms(logits, y, None, 0)
            loss = num / denom
            scaled = scaler.scale(loss)
            scaled.backward()
            scaler.minimize(opt, scaled)
            opt.clear_grad()
            losses.append(loss.item())
        model.eval()
        with paddle.no_grad():
            acc = (model(x).argmax(axis=1) == y).astype("float32").mean().item()
        print(f"{experiment}: initial_loss={losses[0]:.4f} final_loss={losses[-1]:.4f} train_accuracy={acc:.4f}",
              flush=True)
        if not np.isfinite(losses).all() or losses[-1] >= losses[0] * 0.35 or acc < 0.875:
            raise RuntimeError(f"Overfit smoke did not pass: {experiment}")


if __name__ == "__main__":
    main()
