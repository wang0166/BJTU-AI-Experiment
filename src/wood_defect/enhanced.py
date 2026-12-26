"""Offline inference for the independently trained wood-defect classifiers."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_enhanced(root: Path):
    """Load and verify all exported graphs once, then classify RGB crops on CPU."""
    import onnxruntime as ort

    directory = root / "models/enhanced"
    config = json.loads((directory / "config.json").read_text("utf-8"))
    mapping = json.loads((root / "processed/dataset-v1/class_mapping.json").read_text("utf-8"))
    names = [item["name"] for item in sorted(mapping["classes"], key=lambda c: c["id"])]
    if len(names) != 8 or config["names"] != names:
        raise ValueError("增强版类别映射不一致，请检查模型文件。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    sessions = []
    for item in config["models"]:
        path = directory / item["file"]
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"模型文件校验失败 {path.name}")
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        sessions.append((session, item["weight"]))
    temperature = config["temperature"]
    if not sessions or temperature <= 0 or not np.isclose(sum(w for _, w in sessions), 1):
        raise ValueError("增强版模型配置无效。")

    def predict(source: Image.Image) -> list[dict]:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if image.size != (224, 224):
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
        inputs = {"rgb": np.asarray(image, dtype=np.uint8)[None]}
        logits = sum(session.run(None, inputs)[0][0] * w for session, w in sessions)
        logits[names.index("Dead knot")] += config.get("dead_bias", 0.0)
        exp = np.exp((logits - logits.max()) / temperature)
        probabilities = exp / exp.sum()
        return [
            {"label": names[i], "confidence": float(probabilities[i])}
            for i in np.argsort(-probabilities)[:3]
        ]

    predict.review_margin = config.get("review_margin", 0.15)
    return predict
