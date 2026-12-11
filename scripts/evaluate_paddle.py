"""Freeze completed Paddle validation runs, then score the blind split once."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import paddle

from wood_defect.paddle_pipeline.data import Crops, digest, load_manifest, loader
from wood_defect.paddle_pipeline.engine import (
    canonical_hash, configure_device, dataset_path, device_info, json_read,
    restore_model, run_epoch, source_version, write_csv, write_json,
)
from wood_defect.paddle_pipeline.experiments import SEEDS, choose_family

FAMILIES = ("resnet18", "vgg11_bn")


def create_freeze(root, path):
    if path.exists():
        raise FileExistsError(path)
    selected = []
    for family in FAMILIES:
        run, result, config = choose_family(root, family)
        repeat_root = root / "seed_repeats" / family
        summary = json_read(repeat_root / "seed_summary.json")
        if (
            summary["framework"] != "paddlepaddle" or summary["test_status"] != "held_out"
            or tuple(summary["seeds"]) != SEEDS or summary["experiment_id"] != run.name
            or summary["config_sha256"] != result["config_sha256"]
            or summary["source_sha256"] != result["source_sha256"]
            or len(summary["rows"]) != len(SEEDS)
        ):
            raise ValueError(f"Repeat summary is incomplete for {family}")
        for seed, row in zip(SEEDS, summary["rows"], strict=True):
            repeat = json_read(repeat_root / row["result"])
            repeat_config = json_read(repeat_root / row["config"])
            expected = dict(config, seed=seed, experiment_id=row["experiment_id"], counts_toward_15=False)
            if (
                repeat_config != expected or repeat["status"] != "completed"
                or repeat["framework"] != "paddlepaddle" or repeat["phase"] != "validation"
                or repeat["dataset_sha256"] != result["dataset_sha256"]
                or repeat["source_sha256"] != result["source_sha256"]
                or repeat["test_status"] != "held_out"
                or digest(repeat_root / row["checkpoint"]) != repeat["best_checkpoint_sha256"]
            ):
                raise ValueError(f"Invalid Paddle repeat for {family}, seed {seed}")
        checkpoint = run / "best.pdparams"
        if digest(checkpoint) != result["best_checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {checkpoint}")
        selected.append({
            "model": family, "experiment_id": run.name,
            "dataset_sha256": result["dataset_sha256"], "experiment_git_commit": result["git_commit"],
            "source_sha256": result["source_sha256"], "framework_version": result["framework_version"],
            "validation_macro_f1": result["validation_macro_f1"],
            "config": (run / "config.json").relative_to(root).as_posix(),
            "config_sha256": canonical_hash(config),
            "checkpoint": checkpoint.relative_to(root).as_posix(), "checkpoint_sha256": digest(checkpoint),
            "seed_summary_sha256": digest(repeat_root / "seed_summary.json"),
        })
    if selected[0]["dataset_sha256"] != selected[1]["dataset_sha256"]:
        raise ValueError("Models did not use the same dataset")
    version = source_version()
    if not version["git_commit"] or any(entry["source_sha256"] != version["source_sha256"] for entry in selected):
        raise ValueError("Current Paddle source must match the training revision")
    write_json(path, {
        "framework": "paddlepaddle", "framework_version": paddle.__version__,
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "frozen_git_commit": version["git_commit"],
        "evaluation_code_sha256": digest(__file__), "test_used_before_freeze": False,
        "selection": "original validation runs by Macro-F1, then accuracy; three independent repeats",
        "historical_test_access": "The team previously saw PyTorch test results. They are excluded from Paddle selection.",
        "models": selected,
    })


def latency(model, image, device):
    gpu = device.startswith("gpu")
    tensor = paddle.to_tensor(image[None, ...])
    samples = []
    with paddle.no_grad():
        for i in range(40):
            started = time.perf_counter()
            model(tensor)
            if gpu:
                paddle.device.cuda.synchronize()
            if i >= 10:
                samples.append((time.perf_counter() - started) * 1000)
    return {"precision": "float32", "batch_size": 1, "mean_ms": statistics.mean(samples),
            "median_ms": statistics.median(samples), "warmup": 10, "repetitions": 30}


def score(root, path, device):
    freeze = json_read(path)
    version = source_version()
    if (
        freeze["framework"] != "paddlepaddle" or freeze["framework_version"] != paddle.__version__
        or freeze["test_used_before_freeze"] is not False or freeze["frozen_git_commit"] != version["git_commit"]
        or freeze["evaluation_code_sha256"] != digest(__file__)
        or {row["model"] for row in freeze["models"]} != set(FAMILIES) or len(freeze["models"]) != 2
    ):
        raise ValueError("Use the frozen Paddle configuration and evaluation revision")
    plans = []
    for entry in freeze["models"]:
        config = json_read(root / entry["config"])
        checkpoint = root / entry["checkpoint"]
        if (
            version["source_sha256"] != entry["source_sha256"]
            or canonical_hash(config) != entry["config_sha256"] or digest(checkpoint) != entry["checkpoint_sha256"]
        ):
            raise ValueError(f"Frozen source, model, or configuration changed: {entry['model']}")
        dataset = dataset_path(config)
        names, splits, fingerprints = load_manifest(dataset)
        if fingerprints != entry["dataset_sha256"]:
            raise ValueError("Dataset differs from the freeze")
        plans.append((entry, config, checkpoint, dataset, names, splits["test"]))
    configure_device(device)
    out = root / "final_test"
    out.mkdir(exist_ok=False)  # An attempt reserves the only official output directory.
    write_json(out / "attempt.json", {"status": "running", "freeze_sha256": digest(path)})
    for entry, config, checkpoint, dataset, names, rows in plans:
        target = out / entry["model"]
        target.mkdir()
        model = restore_model(config, checkpoint)
        test = Crops(dataset, rows, config)
        # Use the same AMP policy as the validation run. Timing is reported separately in FP32.
        metrics = run_epoch(model, loader(test, config), names, amp=config["amp"] and device.startswith("gpu"), collect=True)
        predictions = metrics.pop("predictions")
        write_csv(target / "predictions.csv", [
            {"crop_path": row["crop_path"], "source_group": row["source_group"], "true_id": y,
             "true_class": names[y], "predicted_id": p, "predicted_class": names[p], "confidence": c}
            for row, (y, p, c) in zip(rows, predictions, strict=True)
        ])
        write_json(target / "test_result.json", {
            **device_info(device), **metrics, "split": "test", "checkpoint_sha256": entry["checkpoint_sha256"],
            "latency": latency(model, test[0][0], device),
        })
    write_json(out / "attempt.json", {"status": "completed", "freeze_sha256": digest(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "test"))
    parser.add_argument("--output", type=Path, default=ROOT / "experiments_paddle")
    parser.add_argument("--device", default="gpu:0", choices=("cpu", "gpu:0"))
    args = parser.parse_args()
    root = args.output.resolve()
    path = root / "final_freeze.json"
    if args.action == "freeze":
        create_freeze(root, path)
    else:
        score(root, path, args.device)


if __name__ == "__main__":
    main()
