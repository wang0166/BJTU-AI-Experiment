"""Validate a ResNet18 training step, checkpoint, and CUDA batch sizes."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from vgg_smoke_test import (
    PROJECT_ROOT,
    count_parameters,
    parse_probe_batches,
    probe_cuda_training_batches,
    select_device,
)

import torch
import torchvision

from wood_defect.models import build_model, load_model_checkpoint, save_model_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--probe-batches", type=parse_probe_batches, default="8,16,32,48,64")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--log-path", type=Path, default=PROJECT_ROOT / "artifacts/resnet_smoke_test.log")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    model = build_model("resnet18").to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    images = torch.randn(args.batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 8, (args.batch_size,), device=device)
    initial_head = model.fc.weight.detach().clone()
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024)
    with torch.amp.autocast(device_type=device.type, enabled=amp):
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels)
    if logits.shape != (args.batch_size, 8) or not torch.isfinite(logits).all():
        raise RuntimeError("Expected finite logits of shape [batch_size, 8]")
    if not torch.isfinite(loss):
        raise RuntimeError("Training loss is not finite")

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Missing or non-finite gradients")
    scaler.step(optimizer)
    scaler.update()
    if torch.equal(initial_head, model.fc.weight):
        raise RuntimeError("The optimizer did not update the classifier")
    optimizer.zero_grad(set_to_none=True)

    model.eval()
    with tempfile.TemporaryDirectory(prefix="resnet18_smoke_") as temp_dir:
        checkpoint = save_model_checkpoint(model, Path(temp_dir) / "model.pt")
        restored, config = load_model_checkpoint(checkpoint, map_location=device)
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(images[:1]), restored(images[:1]), rtol=0, atol=0)

    functional = {
        "input_shape": list(images.shape),
        "output_shape": list(logits.shape),
        "loss": loss.item(),
        "gradients_finite": True,
        "parameter_updated": True,
        "checkpoint_round_trip_exact": True,
        "amp_enabled": amp,
    }
    del restored, optimizer, images, labels, logits, loss, initial_head
    memory = probe_cuda_training_batches(model, args.probe_batches, config.num_classes)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if amp else "CPU",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "seed": args.seed,
        "model_config": config.to_dict(),
        "parameter_count": count_parameters(model),
        "functional_smoke": functional,
        "cuda_batch_probe": memory,
    }
    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    args.log_path.write_text(content + "\n", encoding="utf-8")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
