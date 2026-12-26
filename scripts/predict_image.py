"""Classify one wood-defect crop with the enhanced or original models."""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image

ORIGINAL_MODELS = ("resnet18", "vgg11_bn")
MODELS = (("enhanced",) if (ROOT / "models/enhanced/config.json").is_file() else ()) + ORIGINAL_MODELS
INPUT_SIZE = (224, 224)


@lru_cache(maxsize=len(MODELS))
def load_predictor(model_name: str, device: str):
    if model_name == "enhanced":
        if device != "cpu":
            raise ValueError("增强版使用 CPU 推理，请选择 --device cpu。")
        from wood_defect.enhanced import load_enhanced

        return load_enhanced(ROOT)

    import paddle
    from wood_defect.paddle_pipeline.data import digest
    from wood_defect.paddle_pipeline.engine import restore_model

    freeze = json.loads((ROOT / "experiments_paddle/final_freeze.json").read_text("utf-8"))
    entry = next(item for item in freeze["models"] if item["model"] == model_name)
    run_root = ROOT / "experiments_paddle"
    config_path = run_root / entry["config"]
    checkpoint = run_root / entry["checkpoint"]
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
        raise ValueError(f"Model weights are missing: {checkpoint}. Run git lfs pull first.")
    if digest(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Model weights do not match the frozen release: {checkpoint}")
    config = json.loads(config_path.read_text("utf-8"))
    mapping = json.loads((ROOT / "processed/dataset-v1/class_mapping.json").read_text("utf-8"))
    names = [item["name"] for item in sorted(mapping["classes"], key=lambda item: item["id"])]
    if len(names) != 8 or config["input_size"] != [3, 224, 224]:
        raise ValueError("Unexpected class mapping or model input size")
    mean = np.asarray(config["normalization"]["mean"], dtype="float32")[:, None, None]
    std = np.asarray(config["normalization"]["std"], dtype="float32")[:, None, None]

    paddle.set_device(device)
    if device == "cpu" and sys.platform == "win32" and paddle.is_compiled_with_cuda():
        # The Windows GPU wheel can query cuDNN while constructing CPU Conv2D.
        import paddle.nn.layer.conv as paddle_conv

        paddle_conv.get_cudnn_version = lambda: None
    return restore_model(config, checkpoint), names, mean, std


def available_models() -> tuple[str, ...]:
    """Check the optional model once before advertising it in the demo."""
    if "enhanced" in MODELS:
        try:
            load_predictor("enhanced", "cpu")
        except Exception as error:
            print(f"增强版加载失败，默认使用 ResNet18。原因为 {error}", file=sys.stderr)
            return ORIGINAL_MODELS
    return MODELS


def predict_image(source: Image.Image, model_name: str, device: str = "cpu") -> list[dict[str, str | float]]:
    if model_name == "enhanced":
        return load_predictor(model_name, device)(source)

    import paddle

    model, names, mean, std = load_predictor(model_name, device)
    paddle.set_device(device)
    image = source.convert("RGB")
    if image.size != INPUT_SIZE:
        image = image.resize(INPUT_SIZE, Image.Resampling.LANCZOS)
    chw = np.asarray(image, dtype="float32").transpose(2, 0, 1) / 255
    with paddle.no_grad():
        probabilities = paddle.nn.functional.softmax(
            model(paddle.to_tensor(((chw - mean) / std)[None, ...])), axis=1
        ).numpy()[0]
    return [
        {"label": names[index], "confidence": float(probabilities[index])}
        for index in np.argsort(probabilities)[::-1][:3]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image of a single defect (JPG or PNG)")
    parser.add_argument("--model", choices=MODELS, help="默认优先使用增强版，GPU 使用 ResNet18")
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    args = parser.parse_args()
    if args.model is None:
        args.model = available_models()[0] if args.device == "cpu" else "resnet18"

    try:
        with Image.open(args.image) as source:
            if args.model != "enhanced" and source.size != INPUT_SIZE:
                print(f"Resizing {source.width}x{source.height} to 224x224; use a single-defect crop for meaningful results.")
            predictions = predict_image(source, args.model, args.device)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))
    print(f"Model: {args.model}")
    print(f"Image: {args.image}")
    for rank, prediction in enumerate(predictions, 1):
        print(f"{rank}. {prediction['label']}: {prediction['confidence']:.2%}")


if __name__ == "__main__":
    main()
