"""Check member E figures, sample index and report references against frozen data."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed/dataset-v1"
FIGURES = ROOT / "experiments_paddle/figures"
GALLERY = ROOT / "docs/figures/member_e_spotcheck"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    manifest = read_csv(DATA / "manifest.csv")
    lookup = {row["crop_path"]: row for row in manifest}
    names = [row["name"] for row in json.loads((DATA / "class_mapping.json").read_text(encoding="utf-8"))["classes"]]
    require(len(names) == 8 and len(lookup) == len(manifest) == 9134, "Frozen manifest/mapping")
    statistics = read_csv(DATA / "class_statistics.csv")
    require([row["class_name"] for row in statistics] == names, "Class name order changed")
    for row in statistics:
        class_id = int(row["class_id"])
        for split, field in (("train", "train_count"), ("valid", "valid_count"),
                             ("test", "test_count")):
            count = sum(item["split"] == split and int(item["class_id"]) == class_id
                        for item in manifest)
            require(count == int(row[field]), f"Class statistics mismatch: {class_id}, {split}")
    sampled = read_csv(GALLERY / "sample_index.csv")
    require(len(sampled) == 160 and len({row["crop_path"] for row in sampled}) == 160,
            "Spot-check index must contain 160 unique crops")
    require(Counter(row["class_name"] for row in sampled) == {name: 20 for name in names},
            "Spot-check class coverage")
    reviewed = read_csv(GALLERY / "review_log.csv")
    require(len(reviewed) == 160 and
            {row["crop_path"] for row in reviewed} == {row["crop_path"] for row in sampled} and
            all(row["position_check"] == "visually_checked" for row in reviewed),
            "Paired-gallery review log is incomplete")
    require(Counter(row["semantic_status"] for row in reviewed) ==
            {"no_additional_issue_observed": 140, "neighbor_defect_recorded": 6,
             "tiny_box_visual_limit": 7, "pending_original_annotator": 7},
            "Review findings differ from the issue ledger")
    prior = {row["crop_path"]: row for row in read_csv(DATA / "spot_check_decisions.csv")}
    require(Counter(row["previous_decision"] for row in sampled if row["previous_decision"]) ==
            {"keep": 6, "keep_record": 7, "keep_manual_review": 7}, "Prior issue decisions changed")
    for row in sampled:
        source = lookup[row["crop_path"]]
        require(row["class_name"] == source["class_name"] and
                row["source_group"] == source["source_group"] and
                row["source_image"] == source["source_image"] and
                row["original_split"] == source["roboflow_split"] and
                row["previous_decision"] == prior.get(row["crop_path"], {}).get("decision", ""),
                "Spot-check traceability mismatch")
        require((ROOT / "dataset" / row["original_split"] / "images" /
                 row["source_image"]).is_file(), "Missing original image")
    for class_id in range(8):
        with Image.open(GALLERY / f"class_{class_id}.jpg") as image:
            require(image.size == (1824, 1280), "Contact sheet dimensions")
            image.verify()

    expected = {
        1: "class_distribution", 2: "vgg_curves", 3: "resnet_curves",
        4: "validation_comparison", 5: "final_test_comparison", 6: "seed_variance",
        7: "resnet_sensitivity", 8: "vgg_sensitivity", 9: "confusion_matrix",
        10: "per_class_metrics", 11: "efficiency", 12: "gradcam",
        13: "error_cases", 14: "source_group_overlap",
    }
    chapter = (ROOT / "docs/report/member_e_analysis.md").read_text(encoding="utf-8")
    report = (ROOT / "docs/report/paddle_report.md").read_text(encoding="utf-8")
    require([int(x) for x in re.findall(r"^### 图 (\d+)", chapter, re.M)] ==
            list(range(1, 15)), "Analysis chapter numbering")
    for number, suffix in expected.items():
        stem = f"fig{number:02d}_{suffix}"
        require((FIGURES / f"{stem}.svg").is_file(), f"Missing SVG: {stem}")
        with Image.open(FIGURES / f"{stem}.png") as image:
            require(image.width >= 800 and image.height >= 500, f"Figure too small: {stem}")
            image.verify()
        require(f"{stem}.png" in chapter and f"{stem}.png" in report,
                f"Figure not cited in both report and chapter: {stem}")
    for family in ("resnet18", "vgg11_bn"):
        result = json.loads((ROOT / "experiments_paddle/final_test" / family /
                             "test_result.json").read_text(encoding="utf-8"))
        require([row["class_name"] for row in result["per_class"]] == names,
                "Final per-class name order changed")
        require(sum(row["support"] for row in result["per_class"]) == 1370,
                "Final test support changed")
        for value in (result["accuracy"], result["macro_f1"]):
            require(f"{value:.4f}" in chapter, f"Published final score absent from chapter: {value}")
    qualitative = json.loads((FIGURES / "qualitative_samples.json").read_text(encoding="utf-8"))
    path = qualitative["gradcam_crop_path"]
    require(path in lookup and lookup[path]["split"] == "test", "Grad-CAM crop is not frozen test")
    for family in ("resnet18", "vgg11_bn"):
        predictions = {row["crop_path"]: row for row in read_csv(
            ROOT / "experiments_paddle/final_test" / family / "predictions.csv")}
        require(qualitative["gradcam_rows"][family] == predictions[path],
                "Grad-CAM explanation differs from published prediction")
        errors = qualitative["error_examples"][family]
        require(len(errors) == 3 and len({(x["true_id"], x["predicted_id"]) for x in errors}) == 3,
                "Error figure lacks distinct confusion pairs")
        require(all(x == predictions[x["crop_path"]] and x["true_id"] != x["predicted_id"]
                    for x in errors), "Error figure differs from official predictions")
    groups = read_csv(DATA / "source_group_audit.csv")
    original = {split: {row["source_group"] for row in groups
                        if split in row["roboflow_splits"].split("+")}
                for split in ("train", "valid", "test")}
    require(len(original["train"] & original["valid"]) == 80 and
            len(original["train"] & original["valid"] & original["test"]) == 77,
            "Original source-group overlap changed")
    frozen = {split: {row["source_group"] for row in manifest if row["split"] == split}
              for split in ("train", "valid", "test")}
    require(not (frozen["train"] & frozen["valid"] or frozen["train"] & frozen["test"]
                 or frozen["valid"] & frozen["test"]), "Frozen source groups overlap")
    print("PASS: 8 class mappings and split counts; 160 traceable samples in 8 readable galleries")
    print("PASS: 14 numbered PNG/SVG figures, report links, final class names and values")
    print("PASS: qualitative samples match predictions; original overlap 80/77, frozen overlap 0")


if __name__ == "__main__":
    main()
