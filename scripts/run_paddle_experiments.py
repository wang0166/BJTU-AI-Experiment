"""Run the Paddle validation matrix or the independent seed repeats."""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wood_defect.paddle_pipeline.engine import canonical_hash, digest, json_read, write_csv, write_json
from wood_defect.paddle_pipeline.experiments import SEEDS, choose_family, configurations


def train(config, output):
    name = config["experiment_id"]
    run = output / name
    cfg = output / "configs" / f"{name}.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    if cfg.exists() and json_read(cfg) != config:
        raise ValueError(f"Resolved configuration changed: {cfg}")
    write_json(cfg, config)
    command = [
        sys.executable, "-u", str(ROOT / "scripts/train_paddle.py"), "--config", str(cfg), "--output", str(run)
    ]
    result_file = run / "result.json"
    if run.exists() and not result_file.is_file() and not (run / "resume.pdstate").is_file():
        raise RuntimeError(f"No recoverable checkpoint in {run}; retain or move the interrupted directory")
    if not result_file.is_file() or json_read(result_file)["status"] != "completed":
        if run.exists():
            command.append("--resume")
        print(f"Training {name}", flush=True)
        with (output / f"{name}.console.log").open("ab") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json_read(result_file)
    if (
        result["config_sha256"] != canonical_hash(config) or result["framework"] != "paddlepaddle"
        or result["phase"] != "validation" or result["test_status"] != "held_out"
        or digest(run / "best.pdparams") != result["best_checkpoint_sha256"]
    ):
        raise ValueError(f"Run is not a completed native validation experiment: {name}")
    print(f"{name}: validation Macro-F1 {result['validation_macro_f1']:.4f}", flush=True)
    return run, result


def evidence(run, result, config):
    keys = (
        "experiment_id", "framework", "framework_version", "device_name", "cuda_version",
        "git_commit", "source_sha256", "config_sha256", "seed", "best_epoch", "last_epoch",
        "stop_reason", "validation_accuracy", "validation_macro_f1", "parameter_count",
        "training_seconds", "peak_gpu_memory_mib", "best_checkpoint_sha256", "test_status",
    )
    return {
        **{key: result[key] for key in keys},
        "model": config["model"]["model_name"], "factor": config["factor"],
        "counts_toward_15": int(config["counts_toward_15"]),
        "config": str(run / "config.json"), "history": str(run / "history.csv"),
        "result": str(run / "result.json"), "checkpoint": str(run / "best.pdparams"),
    }


def registry(output, records):
    # Store paths relative to the result root so the evidence can move as a directory.
    portable = [
        {key: Path(value).relative_to(output).as_posix() if key in {"config", "history", "result", "checkpoint"} else value
         for key, value in row.items()}
        for row in records
    ]
    write_csv(output / "experiment_registry.csv", portable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("all", "resnet18", "vgg11_bn"), default="all")
    parser.add_argument("--stage", choices=("baselines", "matrix", "repeats"), default="matrix")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments_paddle")
    args = parser.parse_args()
    output = args.output.resolve()
    chosen = ("resnet18", "vgg11_bn") if args.family == "all" else (args.family,)
    if args.stage == "repeats":
        for family in chosen:
            candidate, result, config = choose_family(output, family)
            repeat_root = output / "seed_repeats" / family
            rows = []
            for seed in SEEDS:
                trial = dict(config, seed=seed, experiment_id=f"{candidate.name}_seed_{seed}", counts_toward_15=False)
                run, repeat = train(trial, repeat_root)
                if any(repeat[field] != result[field] for field in ("source_sha256", "dataset_sha256", "framework_version")):
                    raise ValueError("Seed repeat changed training revision, dataset or framework version")
                rows.append(evidence(run, repeat, trial))
                registry(repeat_root, rows)
            summary = {"experiment_id": candidate.name, "seeds": SEEDS, "test_status": "held_out",
                       "source_sha256": result["source_sha256"], "framework": "paddlepaddle",
                       "config_sha256": result["config_sha256"], "rows": rows}
            for metric in ("validation_accuracy", "validation_macro_f1"):
                values = [row[metric] for row in rows]
                summary[metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
            for row in rows:
                for path in ("config", "history", "checkpoint", "result"):
                    row[path] = Path(row[path]).relative_to(repeat_root).as_posix()
            write_json(repeat_root / "seed_summary.json", summary)
        return

    records = []
    configs = configurations()
    order = ["resnet18_baseline", "vgg_baseline", *(name for name, cfg in configs.items() if cfg["counts_toward_15"])]
    for name in order:
        config = configs[name]
        if config["model"]["model_name"] not in chosen or (args.stage == "baselines" and config["counts_toward_15"]):
            continue
        run, result = train(config, output)
        records.append(evidence(run, result, config))
        name = "experiment_registry.csv" if args.family == "all" else f"experiment_registry_{args.family}.csv"
        rows = [
            {key: Path(value).relative_to(output).as_posix() if key in {"config", "history", "result", "checkpoint"} else value
             for key, value in row.items()}
            for row in records
        ]
        write_csv(output / name, rows)


if __name__ == "__main__":
    main()
