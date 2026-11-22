"""Stage 6 - freeze (task 3.5).

Computes SHA-256 checksums for every file in the dataset version so later
stages can verify that ``dataset-v1`` was not modified after freezing.
Run this only after the human sample review is resolved.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .common import write_json


def run_freeze(cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256")
    lines = []
    for p in files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = str(p.relative_to(out_dir)).replace("\\", "/")
        lines.append(f"{digest}  {rel}")
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_files": len(files),
        "checksum_file": "checksums.sha256",
        "note": "dataset-v1 is frozen; any change requires a new dataset version",
    }
    write_json(out_dir / "freeze_info.json", summary)
    print(f"frozen {len(files)} files -> checksums.sha256")
    return summary
