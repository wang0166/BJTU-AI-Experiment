"""CLI entry point: ``python -m wood_defect.data <command> [options]``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .audit import run_audit
from .check import run_check
from .common import load_config
from .crop import run_crop
from .freeze import run_freeze
from .split import run_split
from .stats import run_stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="wood_defect.data",
        description="Wood surface defect data pipeline (audit/split/crop/check/stats/freeze)",
    )
    parser.add_argument("command", choices=["audit", "split", "crop", "check", "stats", "freeze"])
    parser.add_argument("--raw-dir", default="dataset", help="original Roboflow dataset (read-only)")
    parser.add_argument("--out-dir", default="processed/dataset-v1", help="output dataset version directory")
    parser.add_argument("--config", default=None, help="optional JSON config overriding processing_config.json")
    parser.add_argument("--limit", type=int, default=None,
                        help="crop only: process at most N boxes (for smoke runs)")
    args = parser.parse_args(argv)

    existing_config = Path(args.out_dir) / "processing_config.json"
    cfg = load_config(
        args.config if args.config else (existing_config if existing_config.exists() else None),
        args.raw_dir,
        args.out_dir,
    )

    if args.command == "audit":
        report = run_audit(cfg)
        t = report["totals"]
        print(f"audit: {t['images']} images, {t['valid_boxes']} valid boxes, "
              f"{t['excluded_boxes']} excluded, {t['source_groups']} source groups")
    elif args.command == "split":
        summary = run_split(cfg)
        for split, s in summary["per_split"].items():
            print(f"split {split}: {s['groups']} groups, {s['images']} images, {s['valid_boxes']} boxes")
        if summary["missing_coverage"]:
            print("MISSING COVERAGE:", summary["missing_coverage"])
    elif args.command == "crop":
        summary = run_crop(cfg, limit=args.limit)
        print(f"crop: {summary['manifest_rows']} crops written "
              f"({summary['invalid_boxes_skipped']} invalid boxes skipped, "
              f"{len(summary['errors'])} errors) in {summary['elapsed_seconds']}s")
    elif args.command == "check":
        run_check(cfg)
    elif args.command == "stats":
        summary = run_stats(cfg)
        print(f"stats: {summary['grand_total']} crops total; "
              f"minority classes: {', '.join(summary['minority_classes'])}")
    elif args.command == "freeze":
        run_freeze(cfg)


if __name__ == "__main__":
    main()
