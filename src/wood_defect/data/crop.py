"""Stage 3 - classification crop generation (tasks 3.1 and 3.2).

For every valid annotation the pipeline creates one 224x224 crop:

1. Convert the YOLO box to pixel coordinates and clamp it to the image.
2. Add ``context_ratio`` (20%) of context around the box (10% per side).
3. Pad the window to a square; enforce ``min_side`` (64 px) when the image
   allows it.
4. Shift the window into image bounds; when the square is larger than the
   image, pad deterministically on a black canvas.
5. Resize to ``target_size`` (224x224) and save as JPEG.

Outputs ``manifest.csv`` where every crop is traceable to its source image,
source group, annotation box index and original box coordinates.
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .common import (
    CLASS_NAMES,
    MANIFEST_FIELDS,
    numeric_id_of,
    parse_box,
    read_csv_rows,
    read_label_file,
    save_config,
    source_group_of,
    write_csv,
    write_json,
    yolo_to_pixel_box,
)


def build_crop_plan(cfg: dict) -> tuple[list[dict], int]:
    """Plan crops for all valid boxes; returns (plan_rows, n_invalid_skipped)."""
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["out_dir"])
    group_chars = int(cfg["source_group_chars"])

    split_of_group: dict[str, str] = {}
    for row in read_csv_rows(out_dir / "group_split.csv"):
        split_of_group[row["source_group"]] = row["split"]

    plan: list[dict] = []
    invalid = 0
    for roboflow_split in ("train", "valid", "test"):
        images_dir = raw_dir / roboflow_split / "images"
        labels_dir = raw_dir / roboflow_split / "labels"
        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem = img_path.stem
            label_path = labels_dir / (stem + ".txt")
            if not label_path.exists():
                continue
            group = source_group_of(stem, group_chars)
            split = split_of_group[group]
            numeric_id = numeric_id_of(stem)
            for line_index, raw_line in read_label_file(label_path):
                class_id, box, reason = parse_box(raw_line)
                if reason is not None:
                    invalid += 1
                    continue
                plan.append({
                    "img_path": str(img_path),
                    "numeric_id": numeric_id,
                    "box_index": line_index,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "split": split,
                    "source_group": group,
                    "source_image": img_path.name,
                    "roboflow_split": roboflow_split,
                    "box": box,
                })
    return plan, invalid


def compute_window(box_px: tuple[float, float, float, float], width: int, height: int,
                   context_ratio: float, min_side: int) -> dict:
    """Square window with context margin, shifted into bounds, deterministic.

    Returns integer geometry including the padding applied when the square
    window is larger than the source image.
    """
    x1, y1, x2, y2 = box_px
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    side = max(bw * (1 + context_ratio), bh * (1 + context_ratio), float(min_side))
    side_i = int(round(side))

    pad_left = pad_top = pad_right = pad_bottom = 0
    if side <= width:
        left = min(max(cx - side / 2, 0.0), width - side)
    else:
        left = 0.0
        pad_left = int(round((side - width) / 2))
        pad_right = (side_i - width) - pad_left
    if side <= height:
        top = min(max(cy - side / 2, 0.0), height - side)
    else:
        top = 0.0
        pad_top = int(round((side - height) / 2))
        pad_bottom = (side_i - height) - pad_top

    left_i, top_i = int(round(left)), int(round(top))
    paste_w = max(0, min(side_i, width - left_i))
    paste_h = max(0, min(side_i, height - top_i))

    return {
        "side": side_i,
        "left": left_i,
        "top": top_i,
        "paste_w": paste_w,
        "paste_h": paste_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "pad_right": pad_right,
        "pad_bottom": pad_bottom,
    }


def run_crop(cfg: dict, limit: int | None = None) -> dict:
    out_dir = Path(cfg["out_dir"])
    target = int(cfg["target_size"])
    quality = int(cfg["jpeg_quality"])

    plan, invalid_boxes = build_crop_plan(cfg)
    if limit is not None:
        plan = plan[:limit]

    started = time.time()
    manifest_rows: list[dict] = []
    errors: list[dict] = []

    for item in plan:
        try:
            with Image.open(item["img_path"]) as im:
                im.load()
                width, height = im.size
                box_px = yolo_to_pixel_box(item["box"], width, height)
                window = compute_window(box_px, width, height,
                                        float(cfg["context_ratio"]), int(cfg["min_side"]))
                side = window["side"]
                canvas = Image.new("RGB", (side, side), (0, 0, 0))
                region = im.crop((window["left"], window["top"],
                                  window["left"] + window["paste_w"],
                                  window["top"] + window["paste_h"]))
                canvas.paste(region, (window["pad_left"], window["pad_top"]))
                crop = canvas.resize((target, target), Image.LANCZOS)
        except Exception as exc:
            errors.append({"source_image": item["source_image"],
                           "box_index": item["box_index"], "error": f"crop_failed: {exc}"})
            continue

        crop_rel = f"{item['split']}/{item['numeric_id']}_{item['box_index']:04d}_c{item['class_id']}.jpg"
        crop_path = out_dir / crop_rel
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path, "JPEG", quality=quality)

        manifest_rows.append({
            "crop_path": crop_rel,
            "source_group": item["source_group"],
            "source_image": item["source_image"],
            "box_index": item["box_index"],
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "split": item["split"],
            "x1": round(box_px[0], 2),
            "y1": round(box_px[1], 2),
            "x2": round(box_px[2], 2),
            "y2": round(box_px[3], 2),
            "crop_x1": window["left"],
            "crop_y1": window["top"],
            "crop_x2": window["left"] + window["paste_w"],
            "crop_y2": window["top"] + window["paste_h"],
            "pad_left": window["pad_left"],
            "pad_top": window["pad_top"],
            "pad_right": window["pad_right"],
            "pad_bottom": window["pad_bottom"],
            "roboflow_split": item["roboflow_split"],
        })

    manifest_rows.sort(key=lambda r: r["crop_path"])
    write_csv(out_dir / "manifest.csv", MANIFEST_FIELDS, manifest_rows)
    save_config(cfg, out_dir)

    summary = {
        "planned_crops": len(plan),
        "manifest_rows": len(manifest_rows),
        "invalid_boxes_skipped": invalid_boxes,
        "errors": errors,
        "elapsed_seconds": round(time.time() - started, 2),
        "crop_rules": {
            "context_ratio": cfg["context_ratio"],
            "min_side": cfg["min_side"],
            "target_size": target,
            "square_padding": "black canvas when window exceeds image bounds",
        },
    }
    write_json(out_dir / "crop_summary.json", summary)
    return summary
