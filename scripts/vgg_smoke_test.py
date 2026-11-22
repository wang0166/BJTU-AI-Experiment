"""Run an auditable VGG11-BN training and checkpoint smoke test."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
import torchvision
from torch import nn

from wood_defect.models import (
    build_vgg11_bn,
    get_model_config,
    load_model_checkpoint,
    save_model_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--head-type", choices=("gap", "standard"), default="gap")
    parser.add_argument(
        "--weights", choices=("none", "imagenet1k_v1"), default="none"
    )
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument(
        "--probe-batches",
        default="2,4,8,16,24,32,48,64",
        help="Comma-separated CUDA training batch sizes, in ascending order.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "vgg_smoke_test.log",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_probe_batches(raw: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--probe-batches must contain comma-separated integers") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError("--probe-batches must contain positive integers")
    if values != sorted(set(values)):
        raise ValueError("--probe-batches must be unique and ascending")
    return values


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def run_functional_smoke(
    *,
    device: torch.device,
    head_type: str,
    weights: str,
    num_classes: int,
    dropout: float,
    batch_size: int,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_vgg11_bn(
        num_classes=num_classes,
        weights=weights,
        head_type=head_type,
        dropout=dropout,
    ).to(device)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    inputs = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, num_classes, (batch_size,), device=device)
    tracked = model.classifier[-1].weight
    before = tracked.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(inputs)
        loss = criterion(logits, labels)
    loss.backward()

    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    gradients_finite = bool(gradients) and all(
        bool(torch.isfinite(gradient).all().item()) for gradient in gradients
    )
    optimizer.step()
    parameter_updated = not torch.equal(before, tracked.detach())

    if not torch.isfinite(logits).all():
        raise RuntimeError("Functional smoke test produced non-finite logits")
    if not torch.isfinite(loss):
        raise RuntimeError("Functional smoke test produced non-finite loss")
    if not gradients_finite:
        raise RuntimeError("Functional smoke test produced missing or non-finite gradients")
    if not parameter_updated:
        raise RuntimeError("Functional smoke test did not update classifier parameters")

    model.eval()
    round_trip_input = inputs[:1].detach()
    with torch.inference_mode():
        expected = model(round_trip_input)
    with tempfile.TemporaryDirectory(prefix="vgg11_bn_smoke_") as temp_dir:
        checkpoint_path = Path(temp_dir) / "model.pt"
        save_model_checkpoint(model, checkpoint_path)
        restored, restored_config = load_model_checkpoint(
            checkpoint_path, map_location=device
        )
        restored.eval()
        with torch.inference_mode():
            actual = restored(round_trip_input)
        checkpoint_matches = torch.equal(expected, actual)
        del restored

    if not checkpoint_matches:
        raise RuntimeError("Checkpoint round trip changed eval logits")

    result = {
        "input_shape": list(inputs.shape),
        "output_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "gradients_finite": gradients_finite,
        "parameter_updated": parameter_updated,
        "checkpoint_round_trip_exact": checkpoint_matches,
        "restored_config": restored_config.to_dict(),
    }
    del inputs, labels, logits, loss, gradients, before, expected, actual
    optimizer.zero_grad(set_to_none=True)
    return model, result


def probe_cuda_training_batches(
    model: nn.Module, candidates: list[int], num_classes: int
) -> dict[str, Any]:
    if not torch.cuda.is_available() or next(model.parameters()).device.type != "cuda":
        return {
            "status": "not_measured_cuda_unavailable",
            "successful_batch_sizes": [],
            "safe_batch_size": None,
            "peak_gpu_memory_mb": None,
        }

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    successful: list[int] = []
    peaks: dict[str, float] = {}
    failure: str | None = None

    for batch_size in candidates:
        inputs = labels = logits = loss = None
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            inputs = torch.randn(batch_size, 3, 224, 224, device="cuda")
            labels = torch.randint(0, num_classes, (batch_size,), device="cuda")
            with torch.amp.autocast(device_type="cuda"):
                logits = model(inputs)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            successful.append(batch_size)
            peaks[str(batch_size)] = round(peak_mb, 2)
        except torch.cuda.OutOfMemoryError:
            failure = f"cuda_out_of_memory_at_batch_{batch_size}"
            optimizer.zero_grad(set_to_none=True)
            break
        finally:
            del inputs, labels, logits, loss
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

    safe = successful[-1] if successful else None
    return {
        "status": "completed" if successful else "no_candidate_succeeded",
        "successful_batch_sizes": successful,
        "safe_batch_size": safe,
        "peak_gpu_memory_mb": peaks.get(str(safe)) if safe is not None else None,
        "peak_gpu_memory_by_batch_mb": peaks,
        "first_failure": failure,
        "note": "Training-step probe with AMP and SGD momentum; use a margin for formal runs.",
    }


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")
    device = select_device(args.device)
    probe_batches = parse_probe_batches(args.probe_batches)

    model, functional = run_functional_smoke(
        device=device,
        head_type=args.head_type,
        weights=args.weights,
        num_classes=args.num_classes,
        dropout=args.dropout,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    memory_probe = probe_cuda_training_batches(model, probe_batches, args.num_classes)
    config = get_model_config(model)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "seed": args.seed,
        "model_config": config.to_dict(),
        "parameter_count": count_parameters(model),
        "functional_smoke": functional,
        "cuda_batch_probe": memory_probe,
    }

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    args.log_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Smoke log written to: {args.log_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
