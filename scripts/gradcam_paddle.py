"""Export Grad-CAM for one sample with Paddle native gradients."""

from __future__ import annotations

import argparse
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
    parser.add_argument("--crop", required=True, help="Exact valid/... crop path from the manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="gpu:0", choices=("cpu", "gpu:0"))
    args = parser.parse_args()
    config = json_read(args.run / "config.json")
    result = json_read(args.run / "result.json")
    checkpoint = args.run / "best.pdparams"
    if result["framework"] != "paddlepaddle" or result["phase"] != "validation" or digest(checkpoint) != result["best_checkpoint_sha256"]:
        raise ValueError("Use a completed Paddle validation run")
    configure_device(args.device)
    data = dataset_path(config)
    _, splits, fingerprint = load_manifest(data)
    rows = [row for row in splits["valid"] if row["crop_path"] == args.crop]
    if len(rows) != 1 or fingerprint != result["dataset_sha256"]:
        raise ValueError("Choose a validation crop from the original frozen dataset")
    crop = Crops(data, rows, config)
    image, _ = crop[0]
    model = restore_model(config, checkpoint)
    if config["model"]["model_name"] == "resnet18":
        target = model.stages[-1][-1].conv2
    else:
        target = next(layer for layer in reversed(list(model.features)) if isinstance(layer, paddle.nn.Conv2D))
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
