"""Replay the published ResNet18 baseline on the frozen validation split (CPU)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import paddle
import paddle.nn.layer.conv as paddle_conv

from wood_defect.paddle_pipeline.data import Crops, load_manifest, loader
from wood_defect.paddle_pipeline.engine import restore_model, run_epoch


def main():
    # Paddle GPU 3.3.0 on Windows may query absent cuDNN even for CPU Conv2D
    # construction. This query is only used to choose a GPU backend.
    paddle.set_device("cpu")
    paddle_conv.get_cudnn_version = lambda: None
    run = ROOT / "experiments_paddle/resnet18_baseline"
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    published = json.loads((run / "result.json").read_text(encoding="utf-8"))
    names, splits, fingerprints = load_manifest(ROOT / config["dataset"])
    if fingerprints != published["dataset_sha256"]:
        raise ValueError("Frozen dataset differs from published baseline")
    model = restore_model(config, run / "best.pdparams")
    valid = Crops(ROOT / config["dataset"], splits["valid"], config)
    score = run_epoch(model, loader(valid, config), names)
    print(json.dumps({"experiment_id": config["experiment_id"], "samples": len(valid),
                      "accuracy": score["accuracy"], "macro_f1": score["macro_f1"],
                      "published_accuracy": published["validation_accuracy"],
                      "published_macro_f1": published["validation_macro_f1"]}, indent=2))
    if abs(score["accuracy"] - published["validation_accuracy"]) > 1e-6 or \
            abs(score["macro_f1"] - published["validation_macro_f1"]) > 1e-6:
        raise ValueError("Replayed validation metrics differ from the published run")
    print("BASELINE VALIDATION REPLAY PASSED")


if __name__ == "__main__":
    main()
