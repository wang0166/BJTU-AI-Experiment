"""Shared helpers for the data pipeline (task 2.1)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

# Fixed 8-class mapping, parsed once from data.yaml.
# ID order and English names must stay identical to data.yaml.
CLASS_NAMES: list[str] = [
    "Crack",
    "Dead knot",
    "Knot missing",
    "Knot with crack",
    "Live Knot",
    "Marrow",
    "Quartzity",
    "Resin",
]
NUM_CLASSES = len(CLASS_NAMES)

ROBOFLOW_SPLITS = ("train", "valid", "test")
FINAL_SPLITS = ("train", "valid", "test")

DEFAULT_CONFIG: dict = {
    "seed": 20261117,
    "source_group_chars": 4,
    "context_ratio": 0.2,
    "min_side": 64,
    "target_size": 224,
    "split_targets": {"train": 57, "valid": 12, "test": 12},
    "jpeg_quality": 95,
    "max_split_attempts": 50,
}

MANIFEST_FIELDS = [
    "crop_path",
    "source_group",
    "source_image",
    "box_index",
    "class_id",
    "class_name",
    "split",
    "x1",
    "y1",
    "x2",
    "y2",
    "crop_x1",
    "crop_y1",
    "crop_x2",
    "crop_y2",
    "pad_left",
    "pad_top",
    "pad_right",
    "pad_bottom",
    "roboflow_split",
]

EXCLUDED_FIELDS = [
    "source_image",
    "box_index",
    "class_id",
    "reason",
    "raw_line",
    "roboflow_split",
]


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def load_config(config_path: Path | None, raw_dir: str, out_dir: str) -> dict:
    """Merge user config (if any) over defaults; write the resolved config
    into the output directory so every stage runs on the same settings."""
    cfg = dict(DEFAULT_CONFIG)
    if config_path and Path(config_path).exists():
        cfg.update(read_json(Path(config_path)))
    cfg["raw_dir"] = str(raw_dir)
    cfg["out_dir"] = str(out_dir)
    return cfg


def save_config(cfg: dict, out_dir: Path) -> None:
    write_json(out_dir / "processing_config.json", cfg)


def write_class_mapping(out_dir: Path) -> None:
    """class_mapping.json: fixed IDs, English names and display names."""
    mapping = {
        "num_classes": NUM_CLASSES,
        "classes": [
            {"id": i, "name": name, "display": name}
            for i, name in enumerate(CLASS_NAMES)
        ],
        "source": "data.yaml (Roboflow export v1, CC BY 4.0)",
        "note": (
            "ID order and names are fixed; display names currently equal the "
            "English names. Reported case must stay consistent with data.yaml."
        ),
    }
    write_json(out_dir / "class_mapping.json", mapping)


def source_group_of(filename_stem: str, chars: int) -> str:
    return filename_stem[:chars]


def numeric_id_of(stem: str) -> str:
    """Roboflow stems look like ``100000000_jpg.rf.<hash>``; the part before
    ``_jpg`` is globally unique in this dataset (verified in audit)."""
    return stem.split("_jpg", 1)[0]


def read_label_file(path: Path) -> list[tuple[int, str]]:
    """Return (line_index, raw_line) pairs. Handles missing trailing newline
    and blank lines without touching the raw data."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return [(i, line.strip()) for i, line in enumerate(text.splitlines()) if line.strip()]


def parse_box(line: str) -> tuple[int | None, dict | None, str | None]:
    """Parse one YOLO line. Returns (class_id, box_dict, error_reason)."""
    parts = line.split()
    if len(parts) != 5:
        return None, None, "malformed_line_field_count"
    try:
        class_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return None, None, "malformed_line_not_numeric"
    if not (0 <= class_id < NUM_CLASSES):
        return class_id, None, "invalid_class_id"
    for name, v in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
        if v != v:  # NaN
            return class_id, None, "malformed_line_not_numeric"
    if w <= 0 or h <= 0:
        return class_id, None, "zero_or_negative_size"
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
        return class_id, None, "coordinates_out_of_range"
    return class_id, {"cx": cx, "cy": cy, "w": w, "h": h}, None


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def yolo_to_pixel_box(box: dict, width: int, height: int) -> tuple[float, float, float, float]:
    """Convert normalized YOLO (cx, cy, w, h) to clamped pixel (x1, y1, x2, y2)."""
    x1 = max(0.0, (box["cx"] - box["w"] / 2) * width)
    y1 = max(0.0, (box["cy"] - box["h"] / 2) * height)
    x2 = min(float(width), (box["cx"] + box["w"] / 2) * width)
    y2 = min(float(height), (box["cy"] + box["h"] / 2) * height)
    return x1, y1, x2, y2
