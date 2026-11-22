"""Stage 1 - audit the raw YOLO dataset (tasks 2.2 and 2.3).

Reads ``<raw_dir>/{train,valid,test}/{images,labels}`` without modifying it
and writes to the output directory:

- ``audit_report.json``      pairing checks, invalid-box breakdown, leakage stats
- ``excluded_boxes.csv``     every excluded box with a reason
- ``source_group_audit.csv`` per-source-group statistics incl. Roboflow split spans
- ``class_mapping.json``     fixed 8-class mapping
- ``processing_config.json`` resolved configuration
"""

from __future__ import annotations

import collections
from pathlib import Path

from PIL import Image

from .common import (
    CLASS_NAMES,
    EXCLUDED_FIELDS,
    NUM_CLASSES,
    ROBOFLOW_SPLITS,
    read_label_file,
    parse_box,
    save_config,
    source_group_of,
    write_class_mapping,
    write_csv,
    write_json,
)


def scan_split(raw_dir: Path, split: str, group_chars: int) -> dict:
    images_dir = raw_dir / split / "images"
    labels_dir = raw_dir / split / "labels"

    image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    label_files = sorted(p for p in labels_dir.iterdir() if p.suffix.lower() == ".txt")

    image_by_stem = {p.stem: p for p in image_files}
    label_by_stem = {p.stem: p for p in label_files}

    records: list[dict] = []
    excluded: list[dict] = []
    missing_labels = sorted(set(image_by_stem) - set(label_by_stem))
    missing_images = sorted(set(label_by_stem) - set(image_by_stem))

    size_counter: collections.Counter = collections.Counter()
    class_counts = collections.Counter()
    group_images: collections.Counter = collections.Counter()
    group_boxes: collections.Counter = collections.Counter()
    group_class_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    group_roboflow_splits: dict[str, set] = collections.defaultdict(set)

    for stem, img_path in image_by_stem.items():
        group = source_group_of(stem, group_chars)
        group_images[group] += 1
        group_roboflow_splits[group].add(split)

        if stem not in label_by_stem:
            records.append({"stem": stem, "group": group, "status": "missing_label_file",
                            "boxes_total": 0, "boxes_valid": 0})
            continue

        with Image.open(img_path) as im:
            width, height = im.size
            im.load()
        size_counter[(width, height)] += 1

        lines = read_label_file(label_by_stem[stem])
        boxes_total = len(lines)
        boxes_valid = 0
        for line_index, raw_line in lines:
            class_id, box, reason = parse_box(raw_line)
            if reason is not None:
                excluded.append({
                    "source_image": img_path.name,
                    "box_index": line_index,
                    "class_id": "" if class_id is None else class_id,
                    "reason": reason,
                    "raw_line": raw_line,
                    "roboflow_split": split,
                })
                continue
            boxes_valid += 1
            class_counts[class_id] += 1
            group_class_counts[group][class_id] += 1
            records.append({"stem": stem, "group": group, "status": "ok",
                            "boxes_total": boxes_total, "boxes_valid": boxes_valid})

        group_boxes[group] += boxes_valid

    for stem in missing_images:
        excluded.append({
            "source_image": stem + ".txt",
            "box_index": "",
            "class_id": "",
            "reason": "missing_image_file",
            "raw_line": "",
            "roboflow_split": split,
        })

    return {
        "split": split,
        "records": records,
        "excluded": excluded,
        "n_images": len(image_files),
        "n_labels": len(label_files),
        "missing_label_stems": missing_labels,
        "missing_image_stems": missing_images,
        "class_counts": class_counts,
        "size_counter": size_counter,
        "group_images": group_images,
        "group_boxes": group_boxes,
        "group_class_counts": group_class_counts,
        "group_roboflow_splits": group_roboflow_splits,
    }


def run_audit(cfg: dict) -> dict:
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["out_dir"])
    group_chars = int(cfg["source_group_chars"])

    if not raw_dir.exists():
        raise SystemExit(f"raw dataset not found: {raw_dir}")

    parts = [scan_split(raw_dir, s, group_chars) for s in ROBOFLOW_SPLITS]

    all_groups = sorted({g for p in parts for g in p["group_images"]})
    n_groups = len(all_groups)

    # Task 2.3 evidence: how many source groups cross Roboflow splits.
    group_span: dict[str, set] = collections.defaultdict(set)
    for p in parts:
        for g, splits in p["group_roboflow_splits"].items():
            group_span[g].update(splits)
    span_counter = collections.Counter(len(v) for v in group_span.values())

    excluded_rows: list[dict] = []
    for p in parts:
        excluded_rows.extend(p["excluded"])
    excluded_rows.sort(key=lambda r: (r["roboflow_split"], r["source_image"], r["box_index"]))
    write_csv(out_dir / "excluded_boxes.csv", EXCLUDED_FIELDS, excluded_rows)

    # source_group_audit.csv (task 2.3)
    sg_rows = []
    for g in all_groups:
        row = {
            "source_group": g,
            "n_images": sum(p["group_images"][g] for p in parts),
            "n_valid_boxes": sum(p["group_boxes"][g] for p in parts),
            "roboflow_splits": "+".join(sorted(group_span[g])),
            "crosses_roboflow_split": int(len(group_span[g]) > 1),
        }
        for c in range(NUM_CLASSES):
            row[f"class_{c}_boxes"] = sum(p["group_class_counts"][g][c] for p in parts)
        sg_rows.append(row)
    write_csv(out_dir / "source_group_audit.csv",
              list(sg_rows[0].keys()), sg_rows)

    excluded_by_reason = collections.Counter(r["reason"] for r in excluded_rows)
    total_valid = sum(p["group_boxes"][g] for p in parts for g in p["group_boxes"])
    total_boxes_lines = sum(
        sum(r["boxes_total"] for r in p["records"]) + len(
            [e for e in p["excluded"] if e["reason"] not in ("missing_image_file",)])
        for p in parts)

    report = {
        "raw_dir": str(raw_dir),
        "source_group_rule": f"first {group_chars} characters of the filename stem",
        "totals": {
            "images": sum(p["n_images"] for p in parts),
            "label_files": sum(p["n_labels"] for p in parts),
            "annotation_lines": total_boxes_lines,
            "valid_boxes": total_valid,
            "excluded_boxes": len(excluded_rows),
            "source_groups": n_groups,
        },
        "per_roboflow_split": {
            p["split"]: {
                "images": p["n_images"],
                "labels": p["n_labels"],
                "missing_label_files": len(p["missing_label_stems"]),
                "missing_image_files": len(p["missing_image_stems"]),
                "valid_boxes": sum(p["group_boxes"][g] for g in p["group_boxes"]),
                "class_counts": {CLASS_NAMES[c]: p["class_counts"][c] for c in range(NUM_CLASSES)},
            }
            for p in parts
        },
        "pairing": {
            "images_without_label": [
                {"split": p["split"], "stems": p["missing_label_stems"]} for p in parts
                if p["missing_label_stems"]],
            "labels_without_image": [
                {"split": p["split"], "stems": p["missing_image_stems"]} for p in parts
                if p["missing_image_stems"]],
            "duplicate_stems": [],
        },
        "image_sizes": {f"{w}x{h}": n for (w, h), n in sorted(size_counter_items(parts))},
        "class_distribution_valid_boxes": {
            CLASS_NAMES[c]: sum(p["class_counts"][c] for p in parts) for c in range(NUM_CLASSES)
        },
        "excluded_boxes_by_reason": dict(excluded_by_reason),
        "source_group_stats": {
            "n_groups": n_groups,
            "groups_per_roboflow_split_span": {f"{k}_splits": v for k, v in sorted(span_counter.items())},
            "groups_crossing_roboflow_splits": sum(v for k, v in span_counter.items() if k > 1),
            "leakage_note": (
                "A source group crossing >1 Roboflow split means near-duplicate frames of the "
                "same wood panel land in different Roboflow splits; the original split must not "
                "be used for final accuracy."
            ),
        },
        "notes": [
            "Label files without trailing newline are parsed with splitlines.",
            "Raw dataset is read-only; nothing under raw_dir is modified.",
        ],
    }
    write_json(out_dir / "audit_report.json", report)
    write_class_mapping(out_dir)
    save_config(cfg, out_dir)
    return report


def size_counter_items(parts):
    merged: collections.Counter = collections.Counter()
    for p in parts:
        merged.update(p["size_counter"])
    return merged.items()
