"""Stage 4 - dataset validation (supports tasks 2.4, 2.5 and 9.4).

``check`` verifies the generated dataset before anyone is allowed to train:

- every source group appears in exactly one split (leakage guard);
- manifest rows match ``group_split.csv``;
- every crop file exists, opens and is exactly ``target_size``;
- no orphan crop files on disk;
- all 8 classes are covered in each split;
- every crop traces back to an existing source image.

Writes ``check_report.json`` and exits non-zero on any failure.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

from PIL import Image

from .common import (
    CLASS_NAMES,
    FINAL_SPLITS,
    NUM_CLASSES,
    read_csv_rows,
    write_json,
)


def run_check(cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    target = int(cfg["target_size"])

    failures: list[str] = []
    warnings: list[str] = []

    # --- group_split.csv: mutual exclusivity -------------------------------
    rows = read_csv_rows(out_dir / "group_split.csv")
    group_to_split: dict[str, str] = {}
    for row in rows:
        g = row["source_group"]
        if g in group_to_split:
            failures.append(f"group {g} appears in group_split.csv more than once")
        group_to_split[g] = row["split"]

    # --- manifest ----------------------------------------------------------
    manifest = read_csv_rows(out_dir / "manifest.csv")
    crop_paths_on_disk = {
        str(p.relative_to(out_dir)).replace("\\", "/")
        for p in out_dir.rglob("*.jpg")
    }
    manifest_paths = {r["crop_path"] for r in manifest}

    missing_files = sorted(manifest_paths - crop_paths_on_disk)
    orphan_files = sorted(crop_paths_on_disk - manifest_paths)
    if missing_files:
        failures.append(f"{len(missing_files)} manifest crops missing on disk, e.g. {missing_files[:5]}")
    if orphan_files:
        failures.append(f"{len(orphan_files)} crop files not in manifest, e.g. {orphan_files[:5]}")

    # --- per-crop verification ---------------------------------------------
    bad_size = 0
    unopenable = 0
    for row in manifest:
        path = out_dir / row["crop_path"]
        if not path.exists():
            continue  # already reported above
        try:
            with Image.open(path) as im:
                if im.size != (target, target):
                    bad_size += 1
        except Exception:
            unopenable += 1
    if bad_size:
        failures.append(f"{bad_size} crops are not {target}x{target}")
    if unopenable:
        failures.append(f"{unopenable} crops cannot be opened")

    # --- traceability -------------------------------------------------------
    missing_sources = set()
    for row in manifest:
        if not (Path(cfg["raw_dir"]) / row["roboflow_split"] / "images" / row["source_image"]).exists():
            missing_sources.add(row["source_image"])
    if missing_sources:
        failures.append(f"{len(missing_sources)} crops reference missing source images")

    # --- split consistency between manifest and group_split -----------------
    mismatched = [
        r["crop_path"] for r in manifest
        if group_to_split.get(r["source_group"]) != r["split"]
    ]
    if mismatched:
        failures.append(f"{len(mismatched)} manifest rows disagree with group_split.csv")
    unknown_groups = {r["source_group"] for r in manifest} - set(group_to_split)
    if unknown_groups:
        failures.append(f"{len(unknown_groups)} source groups in manifest not present in group_split.csv")

    # --- class coverage ------------------------------------------------------
    class_counts: dict[str, collections.Counter] = {s: collections.Counter() for s in FINAL_SPLITS}
    group_counts: dict[str, set] = {s: set() for s in FINAL_SPLITS}
    for row in manifest:
        class_counts[row["split"]][int(row["class_id"])] += 1
        group_counts[row["split"]].add(row["source_group"])
    for split in FINAL_SPLITS:
        missing_classes = [CLASS_NAMES[c] for c in range(NUM_CLASSES) if class_counts[split][c] == 0]
        if missing_classes:
            failures.append(f"split '{split}' lacks classes: {missing_classes}")

    report = {
        "ok": not failures,
        "totals": {
            "source_groups": len(group_to_split),
            "manifest_rows": len(manifest),
            "crop_files_on_disk": len(crop_paths_on_disk),
        },
        "per_split": {
            split: {
                "groups": len(group_counts[split]),
                "crops": sum(class_counts[split].values()),
                "class_counts": {CLASS_NAMES[c]: class_counts[split][c] for c in range(NUM_CLASSES)},
            }
            for split in FINAL_SPLITS
        },
        "failures": failures,
        "warnings": warnings,
    }
    write_json(out_dir / "check_report.json", report)

    if failures:
        print("CHECK FAILED")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("CHECK PASSED")
    for split in FINAL_SPLITS:
        s = report["per_split"][split]
        print(f" {split}: {s['groups']} groups, {s['crops']} crops, all 8 classes covered")
    return report
