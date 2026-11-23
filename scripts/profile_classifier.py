"""Measure inference latency on one validation crop using a run's best model."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from train_classifier import ROOT, read_splits, write_json

import torch

from wood_defect.models import load_model_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result["status"] != "completed":
        parser.error("Training must finish before profiling its best checkpoint")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    model, _ = load_model_checkpoint(run / result["best_checkpoint"], map_location=device)
    model.eval()
    _, _, valid = read_splits((ROOT / config["dataset"]).resolve(), config)
    sample = valid[0][0].unsqueeze(0).to(device)
    warmup, repetitions = 30, 100
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        synchronize()
        samples_ms = []
        for _ in range(repetitions):
            start = time.perf_counter()
            logits = model(sample)
            synchronize()
            samples_ms.append((time.perf_counter() - start) * 1000)

    if logits.shape != (1, config["model"]["num_classes"]) or not torch.isfinite(logits).all():
        raise RuntimeError("The restored checkpoint did not produce finite class logits")
    profile = {
        "split": "valid",
        "batch_size": 1,
        "precision": "float32",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "warmup": warmup,
        "repetitions": repetitions,
        "checkpoint": result["best_checkpoint"],
        "checkpoint_bytes": (run / result["best_checkpoint"]).stat().st_size,
        "mean_inference_ms": statistics.mean(samples_ms),
        "median_inference_ms": statistics.median(samples_ms),
        "scope": "Synchronized forward only. Input is already on the target device.",
    }
    write_json(run / "inference_profile.json", profile)
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
