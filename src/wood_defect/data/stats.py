"""Stage 5 - statistics and distribution chart (task 3.3).

Outputs:

- ``class_statistics.csv``   per-class crop counts per split (and percentages)
- ``group_statistics.csv``   per-split source-group summary
- ``minority_class_report.json``  minority classes referenced by task 3.6
- ``distribution_by_split.svg``   grouped bar chart of class distribution
"""

from __future__ import annotations

import collections
from pathlib import Path

from .common import CLASS_NAMES, FINAL_SPLITS, NUM_CLASSES, read_csv_rows, write_csv, write_json

CLASS_STAT_FIELDS = (
    ["class_id", "class_name"]
    + [f"{s}_count" for s in FINAL_SPLITS]
    + [f"{s}_pct" for s in FINAL_SPLITS]
    + ["total", "total_pct"]
)

SPLIT_COLORS = {"train": "#4C78A8", "valid": "#F58518", "test": "#54A24B"}


def run_stats(cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    manifest = read_csv_rows(out_dir / "manifest.csv")

    counts: dict[str, collections.Counter] = {s: collections.Counter() for s in FINAL_SPLITS}
    groups_per_split: dict[str, set] = {s: set() for s in FINAL_SPLITS}
    images_per_split: dict[str, set] = {s: set() for s in FINAL_SPLITS}
    for row in manifest:
        split = row["split"]
        counts[split][int(row["class_id"])] += 1
        groups_per_split[split].add(row["source_group"])
        images_per_split[split].add(row["source_image"])

    grand_total = sum(sum(c.values()) for c in counts.values())

    rows = []
    for c in range(NUM_CLASSES):
        total = sum(counts[s][c] for s in FINAL_SPLITS)
        row = {"class_id": c, "class_name": CLASS_NAMES[c]}
        for s in FINAL_SPLITS:
            n = counts[s][c]
            row[f"{s}_count"] = n
            row[f"{s}_pct"] = round(100 * n / max(1, sum(counts[s].values())), 2)
        row["total"] = total
        row["total_pct"] = round(100 * total / max(1, grand_total), 2)
        rows.append(row)
    write_csv(out_dir / "class_statistics.csv", CLASS_STAT_FIELDS, rows)

    group_rows = []
    for split in FINAL_SPLITS:
        group_rows.append({
            "split": split,
            "source_groups": len(groups_per_split[split]),
            "source_images": len(images_per_split[split]),
            "crops": sum(counts[split].values()),
        })
    write_csv(out_dir / "group_statistics.csv",
              ["split", "source_groups", "source_images", "crops"], group_rows)

    minority = [
        {"class_id": r["class_id"], "class_name": r["class_name"], "train_count": r["train_count"]}
        for r in rows if r["train_count"] < 300
    ]
    write_json(out_dir / "minority_class_report.json", {
        "threshold_train_count": 300,
        "minority_classes": minority,
        "note": ("Knot missing, Quartzity and Marrow are the expected minority classes; "
                 "imbalance handling must stay on the training split only."),
    })

    _write_svg(out_dir / "distribution_by_split.svg", rows, grand_total)

    return {"grand_total": grand_total, "minority_classes": [m["class_name"] for m in minority]}


def _write_svg(path: Path, rows: list[dict], grand_total: int) -> None:
    """Grouped bar chart (train/valid/test per class) as a standalone SVG."""
    width, height = 960, 560
    left, top, bottom_margin, right_margin = 70, 40, 90, 30
    plot_w, plot_h = width - left - right_margin, height - top - bottom_margin
    max_val = max(max(r[f"{s}_count"] for s in FINAL_SPLITS) for r in rows)
    nice_max = _nice_ceiling(max_val)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="16" fill="#222">'
        f'Class distribution by split (crops, total {grand_total})</text>',
    ]

    # gridlines + y labels
    for i in range(5):
        v = nice_max * i / 4
        y = top + plot_h - plot_h * i / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
                     f'stroke="#dddddd" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="#555" '
                     f'text-anchor="end">{int(v)}</text>')

    group_w = plot_w / NUM_CLASSES
    bar_w = group_w / (len(FINAL_SPLITS) + 1)
    for ci, r in enumerate(rows):
        gx = left + ci * group_w
        for si, split in enumerate(FINAL_SPLITS):
            v = r[f"{split}_count"]
            h = plot_h * v / nice_max
            x = gx + bar_w * (si + 0.5)
            y = top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.8:.1f}" height="{max(h, 0.5):.1f}" '
                         f'fill="{SPLIT_COLORS[split]}"/>')
            if v > 0:
                parts.append(f'<text x="{x + bar_w * 0.4:.1f}" y="{y - 4:.1f}" font-size="10" '
                             f'fill="#333" text-anchor="middle">{v}</text>')
        parts.append(f'<text x="{gx + group_w / 2:.1f}" y="{top + plot_h + 20}" font-size="12" '
                     f'fill="#222" text-anchor="middle">{r["class_name"]}</text>')
        parts.append(f'<text x="{gx + group_w / 2:.1f}" y="{top + plot_h + 36}" font-size="10" '
                     f'fill="#777" text-anchor="middle">id {r["class_id"]}</text>')

    # legend
    lx = left
    for split in FINAL_SPLITS:
        parts.append(f'<rect x="{lx}" y="{height - 40}" width="12" height="12" fill="{SPLIT_COLORS[split]}"/>')
        parts.append(f'<text x="{lx + 16}" y="{height - 30}" font-size="12" fill="#222">{split}</text>')
        lx += 70

    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
                 f'stroke="#999" stroke-width="1"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _nice_ceiling(v: float) -> int:
    import math

    if v <= 0:
        return 1
    exp = math.floor(math.log10(v))
    base = 10 ** exp
    for mult in (1, 2, 2.5, 5, 10):
        if v <= mult * base:
            return int(mult * base)
    return int(10 * base)
