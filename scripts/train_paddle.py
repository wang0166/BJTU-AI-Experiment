"""Train or resume a single Paddle experiment from scratch."""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wood_defect.paddle_pipeline.engine import fit, json_read
from wood_defect.paddle_pipeline.experiments import configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment")
    source.add_argument("--config", type=Path)
    source.add_argument("--list", action="store_true")
    parser.add_argument("--device", default="gpu:0", choices=("cpu", "gpu:0"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pause-after", type=int)
    args = parser.parse_args()
    configs = configurations()
    if args.list:
        for name, config in configs.items():
            print(name, config["model"]["model_name"], config["factor"])
        return
    config = json_read(args.config) if args.config else deepcopy(configs[args.experiment])
    if args.smoke:
        config.update(epochs=2, workers=0, batch_size=8)
    output = args.output or ROOT / ("artifacts/paddle_smoke" if args.smoke else "experiments_paddle") / config["experiment_id"]
    fit(config, output, device=args.device, resume=args.resume,
        sample_limit=16 if args.smoke else None, pause_after=args.pause_after)


if __name__ == "__main__":
    main()
