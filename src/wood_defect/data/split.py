"""Stage 2 - source-group split (task 2.4).

Assigns every source group to exactly one of train/valid/test using a
deterministic, coverage-first greedy algorithm seeded by ``config["seed"]``.

Outputs ``group_split.csv`` with columns:
``source_group, split, n_images, n_valid_boxes`` plus per-class box counts.
"""

from __future__ import annotations

import collections
import random
from pathlib import Path

from .common import (
    CLASS_NAMES,
    FINAL_SPLITS,
    NUM_CLASSES,
    read_csv_rows,
    save_config,
    write_csv,
    write_json,
)

GROUP_SPLIT_FIELDS = (
    ["source_group", "split", "n_images", "n_valid_boxes"]
    + [f"class_{c}_boxes" for c in range(NUM_CLASSES)]
)


def load_group_stats(out_dir: Path) -> dict[str, dict]:
    rows = read_csv_rows(out_dir / "source_group_audit.csv")
    stats: dict[str, dict] = {}
    for row in rows:
        g = row["source_group"]
        classes = collections.Counter(
            {c: int(row[f"class_{c}_boxes"]) for c in range(NUM_CLASSES) if int(row[f"class_{c}_boxes"]) > 0}
        )
        stats[g] = {
            "n_images": int(row["n_images"]),
            "n_valid_boxes": int(row["n_valid_boxes"]),
            "classes": classes,
        }
    return stats


def _assign_once(stats: dict[str, dict], order: list[str], targets: dict[str, int]) -> dict[str, list[str]]:
    assignment: dict[str, list[str]] = {s: [] for s in FINAL_SPLITS}
    assigned: set[str] = set()
    total_groups = len(order)

    # Groups per class, rarest class first - these drive coverage.
    class_group_counts = {
        c: sum(1 for g in order if c in stats[g]["classes"]) for c in range(NUM_CLASSES)
    }
    classes_by_rarity = sorted(range(NUM_CLASSES), key=lambda c: class_group_counts[c])

    # Pass 1: guarantee per-split coverage of every class.
    for c in classes_by_rarity:
        for split in FINAL_SPLITS:
            if any(c in stats[g]["classes"] for g in assignment[split]):
                continue
            candidates = [
                g for g in order
                if g not in assigned and c in stats[g]["classes"] and len(assignment[split]) < targets[split]
            ]
            if not candidates:
                continue  # reported later as a coverage failure
            # Deterministic pick: the group with the most boxes of this class.
            chosen = max(candidates, key=lambda g: (stats[g]["classes"][c], g))
            assignment[split].append(chosen)
            assigned.add(chosen)

    # Pass 2: balance remaining groups toward per-split class-box targets.
    total_boxes = {c: sum(stats[g]["classes"][c] for g in order) for c in range(NUM_CLASSES)}
    desired = {
        split: {c: total_boxes[c] * targets[split] / total_groups for c in range(NUM_CLASSES)}
        for split in FINAL_SPLITS
    }

    def current_boxes(split: str) -> collections.Counter:
        acc: collections.Counter = collections.Counter()
        for g in assignment[split]:
            acc.update(stats[g]["classes"])
        return acc

    current = {s: current_boxes(s) for s in FINAL_SPLITS}

    for g in order:
        if g in assigned:
            continue
        best_split, best_key = None, None
        for split in FINAL_SPLITS:
            if len(assignment[split]) >= targets[split]:
                continue
            deficiency = sum(
                max(0.0, desired[split][c] - current[split][c]) for c in range(NUM_CLASSES)
            )
            key = (deficiency, len(assignment[split]), FINAL_SPLITS.index(split))
            if best_key is None or key > best_key:
                best_split, best_key = split, key
        if best_split is None:
            # All targets full; put into the least-filled split deterministically.
            best_split = min(FINAL_SPLITS, key=lambda s: (len(assignment[s]), FINAL_SPLITS.index(s)))
        assignment[best_split].append(g)
        for c, n in stats[g]["classes"].items():
            current[best_split][c] += n
    return assignment


def run_split(cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    stats = load_group_stats(out_dir)
    targets = cfg["split_targets"]
    if sum(targets.values()) != len(stats):
        raise SystemExit(
            f"split targets {targets} sum to {sum(targets.values())} but there are "
            f"{len(stats)} source groups; adjust processing_config.json split_targets."
        )

    groups = sorted(stats)
    best_assignment: dict[str, list[str]] | None = None
    best_missing: set | None = None
    attempt = 0
    for attempt in range(int(cfg["max_split_attempts"])):
        rng = random.Random(f"{cfg['seed']}-split-{attempt}")
        order = groups[:]
        rng.shuffle(order)
        assignment = _assign_once(stats, order, targets)
        missing = set()
        for split in FINAL_SPLITS:
            present = set()
            for g in assignment[split]:
                present.update(stats[g]["classes"].keys())
            missing |= {c for c in range(NUM_CLASSES) if c not in present}
        if not missing:
            best_assignment = assignment
            best_missing = set()
            break
        if best_missing is None or len(missing) < len(best_missing):
            best_assignment, best_missing = assignment, missing

    if best_assignment is None:
        raise SystemExit("no split assignment achieved class coverage; inspect source_group_audit.csv")

    rows = []
    for split in FINAL_SPLITS:
        for g in sorted(best_assignment[split]):
            s = stats[g]
            row = {
                "source_group": g,
                "split": split,
                "n_images": s["n_images"],
                "n_valid_boxes": s["n_valid_boxes"],
            }
            for c in range(NUM_CLASSES):
                row[f"class_{c}_boxes"] = s["classes"][c]
            rows.append(row)
    rows.sort(key=lambda r: (FINAL_SPLITS.index(r["split"]), r["source_group"]))
    write_csv(out_dir / "group_split.csv", GROUP_SPLIT_FIELDS, rows)

    summary = {
        "seed": cfg["seed"],
        "attempts_used": attempt + 1,
        "targets": targets,
        "per_split": {
            split: {
                "groups": len(best_assignment[split]),
                "images": sum(stats[g]["n_images"] for g in best_assignment[split]),
                "valid_boxes": sum(stats[g]["n_valid_boxes"] for g in best_assignment[split]),
                "class_boxes": {
                    CLASS_NAMES[c]: sum(stats[g]["classes"][c] for g in best_assignment[split])
                    for c in range(NUM_CLASSES)
                },
            }
            for split in FINAL_SPLITS
        },
        "coverage": {
            split: {
                CLASS_NAMES[c]: any(c in stats[g]["classes"] for g in best_assignment[split])
                for c in range(NUM_CLASSES)
            }
            for split in FINAL_SPLITS
        },
        "missing_coverage": sorted(CLASS_NAMES[c] for c in (best_missing or set())),
    }
    write_json(out_dir / "split_summary.json", summary)
    save_config(cfg, out_dir)

    # Hard guarantee: no group in two splits.
    seen: set[str] = set()
    for split in FINAL_SPLITS:
        for g in best_assignment[split]:
            if g in seen:
                raise SystemExit(f"internal error: group {g} assigned twice")
            seen.add(g)
    return summary
