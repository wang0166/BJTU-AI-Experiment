"""Read-only audit of the published Paddle experiments and frozen test record."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments_paddle"
DATA = ROOT / "processed/dataset-v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def differences(base, candidate, prefix=""):
    changes = []
    for key in sorted(set(base) | set(candidate)):
        if not prefix and key in {"experiment_id", "factor", "counts_toward_15"}:
            continue
        name = f"{prefix}.{key}" if prefix else key
        left, right = base.get(key), candidate.get(key)
        if isinstance(left, dict) and isinstance(right, dict):
            changes.extend(differences(left, right, name))
        elif left != right:
            changes.append(name)
    return changes


def audit():
    freeze_path = RUNS / "final_freeze.json"
    freeze = read_json(freeze_path)
    require(freeze["framework"] == "paddlepaddle" and freeze["test_used_before_freeze"] is False,
            "Invalid Paddle freeze")
    require(read_json(RUNS / "final_test/attempt.json") ==
            {"status": "completed", "freeze_sha256": digest(freeze_path)}, "Test attempt differs from freeze")
    assignments = rows(DATA / "group_split.csv")
    groups = {row["source_group"]: row["split"] for row in assignments}
    require(len(groups) == len(assignments) == 81, "Duplicate/missing source groups")
    require(Counter(groups.values()) == {"train": 57, "valid": 12, "test": 12}, "Incorrect group split")
    manifest = rows(DATA / "manifest.csv")
    require(Counter(row["split"] for row in manifest) ==
            {"train": 6319, "valid": 1445, "test": 1370}, "Incorrect crop split")
    require(all(groups.get(row["source_group"]) == row["split"] for row in manifest),
            "Source group leakage in manifest")
    fingerprints = {name: digest(DATA / name) for name in
                    ("manifest.csv", "group_split.csv", "class_mapping.json")}
    names = [item["name"] for item in read_json(DATA / "class_mapping.json")["classes"]]
    require(len(names) == 8 and all({int(row["class_id"]) for row in manifest
                                    if row["split"] == split} == set(range(8))
                                    for split in ("train", "valid", "test")), "Class coverage")
    registry = rows(RUNS / "experiment_registry.csv")
    require(len(registry) == 17 and len({r["experiment_id"] for r in registry}) == 17,
            "Expected two baselines and 15 tuning runs")
    require(Counter(r["counts_toward_15"] for r in registry) == {"1": 15, "0": 2},
            "Incorrect completed tuning count")
    baselines = {r["model"]: read_json(RUNS / r["config"]) for r in registry
                 if r["factor"] == "baseline"}
    require(set(baselines) == {"resnet18", "vgg11_bn"}, "Missing baseline")
    for key in ("dataset", "input_size", "normalization", "imbalance_strategy"):
        require(baselines["resnet18"][key] == baselines["vgg11_bn"][key],
                f"Baseline fairness differs in {key}")
    require(all(c["model"]["weights"] == "none" for c in baselines.values()),
            "Pretrained baseline found")
    hashes = set()
    matrix = []
    for record in registry:
        config = read_json(RUNS / record["config"])
        result = read_json(RUNS / record["result"])
        history = rows(RUNS / record["history"])
        checkpoint = RUNS / record["checkpoint"]
        require(config["experiment_id"] == record["experiment_id"] == result["experiment_id"],
                "Experiment ID mismatch")
        require(result["status"] == "completed" and result["phase"] == "validation"
                and result["test_status"] == "held_out", "Incomplete validation run")
        require(config["model"]["model_name"] == record["model"] and
                config["model"]["weights"] == "none", "Model/initialization mismatch")
        require(result["dataset_sha256"] == fingerprints, "Dataset fingerprint mismatch")
        require(canonical_hash(config) == record["config_sha256"] == result["config_sha256"],
                "Config hash mismatch")
        require(record["config_sha256"] not in hashes, "Repeated configuration counted")
        hashes.add(record["config_sha256"])
        require(digest(checkpoint) == record["best_checkpoint_sha256"] ==
                result["best_checkpoint_sha256"], "Checkpoint hash mismatch")
        require(len(history) == int(record["last_epoch"]), "History length mismatch")
        require(abs(float(record["validation_macro_f1"]) - result["validation_macro_f1"]) < 1e-12,
                "Registry metric mismatch")
        base = baselines[record["model"]]
        changed = differences(base, config)
        if "optimizer.name" in changed:
            changed = [key for key in changed if key not in
                       {"optimizer.betas", "optimizer.momentum"}]
        require(len(changed) <= 2 and (not changed if record["factor"] == "baseline" else changed),
                "Experiment changed more than two parameters")
        matrix.append({
            "experiment_id": record["experiment_id"], "model": record["model"],
            "base_config": "resnet18_baseline" if record["model"] == "resnet18" else "vgg_baseline",
            "controlled_variable": "+".join(changed) if changed else "baseline",
            "initialization_policy": "random/no pretrained weights", "seed": record["seed"],
            "status": "completed", "result_path": record["result"],
            "checkpoint_path": record["checkpoint"], "config_path": record["config"],
            "counts_toward_15": record["counts_toward_15"],
        })
    planned_path = ROOT / "configs/paddle_planned/vgg_t06_no_augmentation.json"
    planned = read_json(planned_path)
    base = baselines["vgg11_bn"]
    expected = dict(base, experiment_id="vgg_t06_no_augmentation", augmentation=None,
                    factor="No training augmentation", counts_toward_15=True)
    require(planned == expected and canonical_hash(planned) not in hashes,
            "Planned run must differ from baseline only by augmentation")
    matrix.append({"experiment_id": planned["experiment_id"], "model": "vgg11_bn",
                   "base_config": "vgg_baseline", "controlled_variable": "augmentation",
                   "initialization_policy": "random/no pretrained weights", "seed": str(planned["seed"]),
                   "status": "planned/untrained", "result_path": "", "checkpoint_path": "",
                   "config_path": planned_path.relative_to(ROOT).as_posix(), "counts_toward_15": "0"})
    require(len(matrix) == 18, "Experiment matrix must have 18 configurations")
    require(rows(RUNS / "experiment_matrix.csv") == matrix,
            "Published experiment matrix differs from audited registry")
    final = []
    for model in freeze["models"]:
        family = model["model"]
        selected = next(r for r in registry if r["experiment_id"] == model["experiment_id"])
        require(model["dataset_sha256"] == fingerprints and
                model["config_sha256"] == selected["config_sha256"] and
                model["checkpoint_sha256"] == selected["best_checkpoint_sha256"],
                "Frozen selection differs from registry")
        require(digest(RUNS / model["checkpoint"]) == model["checkpoint_sha256"] and
                digest(RUNS / "seed_repeats" / family / "seed_summary.json") ==
                model["seed_summary_sha256"], "Frozen weight/repeat changed")
        summary = read_json(RUNS / "seed_repeats" / family / "seed_summary.json")
        require(len(summary["rows"]) == len(set(summary["seeds"])) == 3 and
                summary["test_status"] == "held_out", "Seed repeats incomplete")
        result = read_json(RUNS / "final_test" / family / "test_result.json")
        predictions = rows(RUNS / "final_test" / family / "predictions.csv")
        require(len(predictions) == 1370 and result["split"] == "test" and
                result["checkpoint_sha256"] == model["checkpoint_sha256"],
                "Final predictions/checkpoint mismatch")
        expected_truth = {r["crop_path"]: int(r["class_id"]) for r in manifest if r["split"] == "test"}
        require({r["crop_path"] for r in predictions} == set(expected_truth),
                "Final test rows differ from manifest")
        confusion = [[0] * 8 for _ in range(8)]
        for row in predictions:
            true_id, pred_id = int(row["true_id"]), int(row["predicted_id"])
            require(true_id == expected_truth[row["crop_path"]] and
                    row["true_class"] == names[true_id] and
                    row["predicted_class"] == names[pred_id], "Prediction label mismatch")
            confusion[true_id][pred_id] += 1
        require(confusion == result["confusion_matrix"], "Final confusion matrix mismatch")
        accuracy = sum(confusion[i][i] for i in range(8)) / 1370
        f1 = [2 * confusion[i][i] / max(1, sum(confusion[i]) +
              sum(confusion[j][i] for j in range(8))) for i in range(8)]
        require(abs(accuracy - result["accuracy"]) < 1e-12 and
                abs(sum(f1) / 8 - result["macro_f1"]) < 1e-12,
                "Published final metrics disagree with predictions")
        final.append((family, model["experiment_id"], accuracy, sum(f1) / 8))
    return matrix, final, fingerprints


def main():
    matrix, final, fingerprints = audit()
    print("PASS: 81 disjoint groups; 9134 crops; 17 completed unique runs; 18 matrix entries")
    for family, experiment, accuracy, macro_f1 in final:
        print(f"PASS: {family} {experiment}: test n=1370, accuracy={accuracy:.6f}, macro_f1={macro_f1:.6f}")
    print("Dataset SHA-256:", fingerprints)


if __name__ == "__main__":
    main()
