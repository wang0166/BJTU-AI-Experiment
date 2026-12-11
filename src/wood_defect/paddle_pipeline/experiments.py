"""Resolve the historical experiment designs into Paddle-only configurations."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .engine import ROOT, json_read

VERSION = "3.3.0"
SEEDS = (20261208, 20261209, 20261210)


def configurations():
    config_dir = ROOT / "configs"
    baseline = json_read(config_dir / "resnet18_baseline.json")
    baseline.update(framework="paddlepaddle", framework_version=VERSION,
                    label_smoothing=0.0, counts_toward_15=False, factor="baseline", workers=0)
    result = {baseline["experiment_id"]: baseline}
    for variant in json_read(config_dir / "resnet18_experiments.json"):
        config = deepcopy(baseline)
        config.update(experiment_id=variant["id"], factor=variant["factor"], counts_toward_15=True)
        for field in ("optimizer", "model"):
            config[field].update(variant.get(field, {}))
        if config["optimizer"]["name"] == "adamw":
            config["optimizer"].pop("momentum", None)
        result[config["experiment_id"]] = config

    for name, field, value, factor in (
        ("d_r18_no_augmentation", "augmentation", None, "No training augmentation"),
        ("d_r18_unweighted_ce", "imbalance_strategy", "none", "Unweighted cross-entropy"),
    ):
        result[name] = {**deepcopy(baseline), field: value, "experiment_id": name,
                        "factor": factor, "counts_toward_15": True}

    for path in sorted((config_dir / "experiments").glob("vgg_*.json")):
        source = json_read(path)
        config = deepcopy(baseline)
        config.update(
            experiment_id=source["experiment_id"], seed=source["seed"],
            epochs=source["epochs"], patience=source["early_stopping_patience"],
            batch_size=source["batch_size"],
            imbalance_strategy=("inverse_frequency_weighted_cross_entropy"
                                if source["imbalance_strategy"] == "weighted_ce" else source["imbalance_strategy"]),
            label_smoothing=source["label_smoothing"],
            counts_toward_15=path.stem != "vgg_baseline",
            factor={
                "vgg_baseline": "baseline", "vgg_t01_lr_010": "SGD learning rate",
                "vgg_t02_lr_001": "SGD learning rate",
                "vgg_t03_adamw": "Optimizer and learning rate (combo)",
                "vgg_t04_label_smoothing": "Label smoothing",
                "vgg_t05_unweighted_ce": "Unweighted cross-entropy",
            }[path.stem],
            model={"model_name": "vgg11_bn", "num_classes": 8, "weights": source["weights"],
                   "head_type": source["head_type"], "dropout": source["dropout"]},
        )
        config["scheduler"]["warmup_epochs"] = source["warmup_epochs"]
        config["optimizer"].update(name=source["optimizer"], lr=source["learning_rate"],
                                   momentum=source["momentum"], weight_decay=source["weight_decay"])
        if source["augmentation"] != "conservative":
            raise ValueError(f"Unrecognized VGG augmentation in {path.name}")
        config["augmentation"]["color_jitter"]["saturation"] = 0.05
        if config["optimizer"]["name"] == "adamw":
            config["optimizer"].pop("momentum", None)
            config["optimizer"]["betas"] = [0.9, 0.999]
        result[config["experiment_id"]] = config
    if sum(config["counts_toward_15"] for config in result.values()) != 15:
        raise ValueError("The Paddle matrix must contain 15 controlled experiments, excluding both baselines")
    return result


def choose_family(root, family):
    qualified = []
    for name, config in configurations().items():
        if config["model"]["model_name"] != family:
            continue
        run = Path(root) / name
        result = json_read(run / "result.json")
        if (
            result["framework"] != "paddlepaddle" or result["framework_version"] != VERSION
            or result["status"] != "completed" or result["phase"] != "validation"
            or result["test_status"] != "held_out"
            or json_read(run / "config.json") != config
        ):
            raise ValueError(f"Candidate run has not completed the Paddle validation protocol: {name}")
        qualified.append((run, result, config))
    if len({row[1]["source_sha256"] for row in qualified}) != 1:
        raise ValueError("Candidate runs must use the same Paddle source revision")
    return max(qualified, key=lambda row: (row[1]["validation_macro_f1"], row[1]["validation_accuracy"]))
