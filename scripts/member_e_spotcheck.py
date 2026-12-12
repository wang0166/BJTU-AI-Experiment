"""Build reproducible 20-per-class contact sheets from the frozen manifest."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed/dataset-v1"
OUTPUT = ROOT / "docs/figures/member_e_spotcheck"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def source_preview(image, row):
    x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1, 64) * 2.2
    region = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    context = image.crop(region).resize((224, 224), Image.Resampling.BICUBIC)
    scale = 224 / max(1, region[2] - region[0])
    draw = ImageDraw.Draw(context)
    box = tuple(round((v - offset) * scale) for v, offset in
                zip((x1, y1, x2, y2), (region[0], region[1], region[0], region[1]), strict=True))
    draw.rectangle(box, outline="red", width=3)
    return context


def select(class_rows, flagged):
    priority = [row for row in class_rows if row["crop_path"] in flagged]
    candidates = sorted((row for row in class_rows if row["crop_path"] not in flagged),
                        key=lambda row: hashlib.sha256(row["crop_path"].encode()).hexdigest())
    selected = priority[:]
    used_groups = {row["source_group"] for row in selected}
    for row in candidates:
        if len(selected) == 20:
            break
        if row["source_group"] not in used_groups:
            selected.append(row)
            used_groups.add(row["source_group"])
    for row in candidates:
        if len(selected) == 20:
            break
        if row not in selected:
            selected.append(row)
    if len(selected) != 20:
        raise ValueError("Each class needs 20 crops")
    return selected


def main():
    manifest = read_csv(DATA / "manifest.csv")
    decisions = {row["crop_path"]: row for row in read_csv(DATA / "spot_check_decisions.csv")}
    by_class = defaultdict(list)
    for row in manifest:
        by_class[int(row["class_id"])].append(row)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for class_id in range(8):
        chosen = select(by_class[class_id], decisions)
        sheet = Image.new("RGB", (4 * 456, 5 * 256), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chosen):
            x, y = (index % 4) * 456, (index // 4) * 256
            with Image.open(DATA / row["crop_path"]) as crop:
                sheet.paste(crop.convert("RGB"), (x, y + 24))
            source = ROOT / "dataset" / row["roboflow_split"] / "images" / row["source_image"]
            with Image.open(source) as original:
                sheet.paste(source_preview(original.convert("RGB"), row), (x + 224, y + 24))
            tag = f"{class_id}-{index + 1:02d}  {row['class_name']}  {row['source_group']}"
            draw.text((x + 3, y + 3), tag, fill="black")
            decision = decisions.get(row["crop_path"], {})
            records.append({
                "sample_id": f"{class_id}-{index + 1:02d}", "class_id": class_id,
                "class_name": row["class_name"], "crop_path": row["crop_path"],
                "source_group": row["source_group"], "original_split": row["roboflow_split"],
                "source_image": row["source_image"], "box_index": row["box_index"],
                "box_short_side_px": min(float(row["x2"]) - float(row["x1"]),
                                         float(row["y2"]) - float(row["y1"])),
                "previous_flag": decision.get("primary_flag", ""),
                "previous_decision": decision.get("decision", ""),
            })
        sheet.save(OUTPUT / f"class_{class_id}.jpg", quality=88, subsampling=0)
    with (OUTPUT / "sample_index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Created 8 contact sheets and {len(records)} traceable sample rows in {OUTPUT}")


if __name__ == "__main__":
    main()
