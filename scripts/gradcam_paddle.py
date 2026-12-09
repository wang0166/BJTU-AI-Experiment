"""Export Grad-CAM for one sample with Paddle native gradients."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import paddle
from PIL import Image

from wood_defect.paddle_pipeline.data import Crops, digest, load_manifest
from wood_defect.paddle_pipeline.engine import configure_device, dataset_path, json_read, restore_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--crop", required=True, help="Crop path as recorded in the frozen manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="gpu:0", choices=("cpu", "gpu:0"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true", help="Explain a crop already scored in the official test")
    mode.add_argument("--smoke", action="store_true", help="Verify only, using a validation crop and smoke weights")
    args = parser.parse_args()
    config = json_read(args.run / "config.json")
    result = json_read(args.run / "result.json")
    checkpoint = args.run / "best.pdparams"
    sha = digest(checkpoint)
    if (
        result["framework"] != "paddlepaddle" or result["status"] != "completed"
        or result["phase"] != ("smoke" if args.smoke else "validation")
        or sha != result["best_checkpoint_sha256"]
    ):
        raise ValueError("Use a completed Paddle run of the requested type")
    split = "valid"
    if args.final:
        root = args.run.resolve().parent
        freeze_path = root / "final_freeze.json"
        attempt = json_read(root / "final_test/attempt.json")
        if attempt["status"] != "completed" or attempt["freeze_sha256"] != digest(freeze_path):
            raise ValueError("Generate final Grad-CAM only after the official test is complete")
        family = config["model"]["model_name"]
        entries = json_read(freeze_path)["models"]
        entry = next(row for row in entries if row["model"] == family)
        if (root / entry["checkpoint"]).resolve() != checkpoint.resolve() or entry["checkpoint_sha256"] != sha:
            raise ValueError("Use the frozen checkpoint used in the official test")
        with (root / "final_test" / family / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            if not any(row["crop_path"] == args.crop for row in csv.DictReader(stream)):
                raise ValueError("The crop must already appear in the official test predictions")
        split = "test"
    configure_device(args.device)
    data = dataset_path(config)
    _, splits, fingerprint = load_manifest(data)
    rows = [row for row in splits[split] if row["crop_path"] == args.crop]
    if len(rows) != 1 or fingerprint != result["dataset_sha256"]:
        raise ValueError(f"Choose a {split} crop from the original frozen dataset")
    crop = Crops(data, rows, config)
    image, _ = crop[0]
    model = restore_model(config, checkpoint)
    if config["model"]["model_name"] == "resnet18":
        target = model.stages[-1][-1].conv2
    else:
        target = next(layer for layer in reversed(model.features.sublayers()) if isinstance(layer, paddle.nn.Conv2D))
    captured = []
    hook = target.register_forward_post_hook(lambda layer, inputs, out: captured.append(out))
    try:
        logits = model(paddle.to_tensor(image[None, ...]))
    finally:
        hook.remove()
    features = captured[0]
    label = logits.argmax(axis=1).item()
    grads, = paddle.grad(logits[0, label], features)
    weights = grads.mean(axis=(2, 3), keepdim=True)
    heat = (weights * features).sum(axis=1, keepdim=True).clip(min=0)
    heat = paddle.nn.functional.interpolate(heat, size=(224, 224), mode="bilinear", align_corners=False)
    values = heat.detach().numpy()[0, 0]
    values = (values - values.min()) / max(values.max() - values.min(), 1e-12)
    color = np.stack([values, values**2 * 0.35, 1 - values], axis=2) * 255
    with Image.open(data / args.crop) as original:
        overlay = Image.blend(original.convert("RGB"), Image.fromarray(color.astype(np.uint8)), 0.44)
    with args.output.open("xb") as stream:
        overlay.save(stream, "PNG")


if __name__ == "__main__":
    main()
