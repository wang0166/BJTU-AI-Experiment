"""Fine-tune a classifier on the original training groups. No test loader here."""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny, resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wood_defect.paddle_pipeline.metrics import summarize

DATA = ROOT / "processed/dataset-v1"
WEIGHTS = {
    "r18": ("resnet18-f37072fd.pth", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "dino": ("dinov2_vits14_pretrain.pth", "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
    "convnext": ("convnext_tiny-983f1562.pth", "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", "utf-8")


def verify_data():
    release = json.loads((ROOT / "experiments_paddle/final_freeze.json").read_text("utf-8"))
    fingerprints = release["models"][0]["dataset_sha256"]
    for name, expected in fingerprints.items():
        if sha(DATA / name) != expected:
            raise ValueError(f"Changed dataset file: {name}")
    classes = json.loads((DATA / "class_mapping.json").read_text("utf-8"))["classes"]
    return [c["name"] for c in sorted(classes, key=lambda c: c["id"])], fingerprints


def read_split(split, device):
    if split not in ("train", "valid"):
        raise ValueError("Only training and validation splits are used for model selection")
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    # Cache raw bytes in GPU memory to avoid Windows DataLoader startup and repeated JPEG decoding.
    images = torch.empty((len(rows), 224, 224, 3), dtype=torch.uint8, device=device)
    for start in range(0, len(rows), 128):
        batch = []
        for r in rows[start:start + 128]:
            with Image.open(DATA / r["crop_path"]) as im:
                batch.append(np.asarray(im.convert("RGB")))
        images[start:start + len(batch)].copy_(torch.from_numpy(np.stack(batch)))
    labels = torch.tensor([int(r["class_id"]) for r in rows], device=device)
    sizes = [[float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"])] for r in rows]
    return images, labels, torch.tensor(sizes, device=device)


class DinoClassifier(nn.Module):
    """Combine the image token with pooled local patch features."""

    def __init__(self, size, state):
        super().__init__()
        import timm
        from timm.layers import resample_abs_pos_embed

        self.net = timm.create_model("vit_small_patch14_dinov2", img_size=size, num_classes=0)
        if state is not None:
            state.pop("mask_token")
            state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], self.net.patch_embed.grid_size)
            self.net.load_state_dict(state)
        self.net.requires_grad_(False)
        self.net.blocks[4:].requires_grad_(True)
        self.net.norm.requires_grad_(True)
        self.head = nn.Sequential(nn.BatchNorm1d(768), nn.Dropout(0.2), nn.Linear(768, 8))

    def forward(self, x):
        tokens = self.net.forward_features(x)
        return self.head(torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), dim=1))


class DetailClassifier(nn.Module):
    """Combine fine and coarse texture features, predict box geometry only while training."""

    def __init__(self, state):
        super().__init__()
        net = resnet18()
        if state is not None:
            net.load_state_dict(state)
        self.trunk = nn.Sequential(*list(net.children())[:-3])
        self.final = net.layer4
        self.head = nn.Sequential(nn.BatchNorm1d(1280), nn.Dropout(0.25), nn.Linear(1280, 10))

    def forward(self, x):
        mid = self.trunk(x)
        high = self.final(mid)
        features = torch.cat((mid.mean((2, 3)), high.mean((2, 3)), high.amax((2, 3))), 1)
        logits = self.head(features)
        return logits if self.training else logits[:, :8]


def build_model(arch, size, pretrained=True):
    state = None
    if pretrained:
        filename, digest = WEIGHTS["r18" if arch == "detail" else arch]
        path = ROOT / "artifacts/pretrained" / filename
        if sha(path) != digest:
            raise ValueError(f"Wrong pretrained weights: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
    if arch == "dino":
        return DinoClassifier(size, state)
    if arch == "detail":
        return DetailClassifier(state).to(memory_format=torch.channels_last)
    if arch == "convnext":
        model = convnext_tiny(stochastic_depth_prob=0.05)
        if state is not None:
            model.load_state_dict(state)
        model.classifier[2] = nn.Linear(768, 8)
        return model.to(memory_format=torch.channels_last)
    model = resnet18()
    if state is not None:
        model.load_state_dict(state)
    model.fc = nn.Sequential(nn.Dropout(0.15), nn.Linear(512, 8))
    return model.to(memory_format=torch.channels_last)


@lru_cache
def normalization(device):
    return tuple(
        torch.tensor(v, device=device)[None, :, None, None]
        for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    )


def prepare(raw, size, augment=False, aligned=False):
    x = raw.permute(0, 3, 1, 2).float() / 255
    if augment and aligned:
        # Preserve fine cracks at native resolution without affine interpolation.
        u = torch.rand((4, len(raw), 1, 1, 1), device=x.device) * 2 - 1
        x = torch.where(u[0] > 0, x.flip(2), x)
        x = torch.where(u[1] > 0, x.flip(3), x)
        x = ((x - 0.5) * (1 + 0.08 * u[2]) + 0.5 + 0.04 * u[3]).clamp(0, 1)
    elif augment:
        n = x.shape[0]
        # Preserve grain orientation. Keep the annotated defect close to the centre.
        u = torch.rand((n, 9), device=x.device) * 2 - 1
        angle = u[:, 0] * 0.095
        sx = u[:, 1].sign() * (0.96 + 0.09 * u[:, 2])
        sy = u[:, 3].sign() * (0.96 + 0.09 * u[:, 4])
        c, s = angle.cos(), angle.sin()
        matrix = torch.stack((sx*c, -sy*s, u[:, 5]*0.045, sx*s, sy*c, u[:, 6]*0.045), 1)
        grid = F.affine_grid(matrix.view(n, 2, 3), (n, 3, size, size), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
        contrast = 1 + 0.12 * u[:, 7, None, None, None]
        x = ((x - 0.5) * contrast + 0.5 + 0.055 * u[:, 8, None, None, None]).clamp(0, 1)
    elif size != 224:
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    mean, std = normalization(x.device)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def validate(model, images, size, batch, flips=((),)):
    model.eval()
    outputs = []
    for raw in images.split(batch):
        x = prepare(raw, size)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and len(flips) == 1):
            outputs.append(torch.stack([model(x.flip(d) if d else x).float() for d in flips]))
    return torch.cat(outputs, dim=1).cpu().numpy()


def train(args):
    if args.aligned and args.size != 224:
        raise ValueError("Aligned training needs native 224px inputs")
    if args.batch < 2 or (args.arch in {"detail", "dino"} and 6319 % args.batch == 1):
        raise ValueError("Avoid single-image batches for batch normalization")
    names, fingerprints = verify_data()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    model = build_model(args.arch, args.size).to(dev)
    out = ROOT / "artifacts/enhanced" / args.run
    out.mkdir(parents=True, exist_ok=False)
    weights_key = "r18" if args.arch == "detail" else args.arch
    save_json(out / "config.json", dict(vars(args), dataset_sha256=fingerprints, names=names,
              pretrained_sha256=WEIGHTS[weights_key][1], torch_version=torch.__version__))
    print("Reading frozen training and validation crops", flush=True)
    images, labels, sizes = read_split("train", dev)
    valid, valid_y, _ = read_split("valid", dev)
    truth = valid_y.cpu().numpy()
    counts = labels.bincount()
    weights = (counts.max() / counts.float()).pow(args.balance)[labels]
    weights[sizes.max(1).values < 16] *= args.tiny_weight
    weights /= weights.mean()
    if args.arch == "detail":
        # Auxiliary targets are from training boxes only. No metadata enters inference.
        log_w, log_h = sizes.clamp_min(1).log().unbind(1)
        geometry = torch.stack((log_w - log_h, (log_w + log_h) / 2), 1)
        geometry = (geometry - geometry.mean(0)) / geometry.std(0)
        head = model.head
    elif args.arch == "convnext":
        head = model.classifier[2]
    else:
        head = model.head if args.arch == "dino" else model.fc
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": backbone, "lr": args.lr}, {"params": head.parameters(), "lr": args.head_lr}]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(groups, weight_decay=0.02, fused=dev.type == "cuda")
    steps = math.ceil(len(labels) / args.batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [args.lr, args.head_lr], epochs=args.epochs, steps_per_epoch=steps,
        pct_start=0.12, div_factor=10, final_div_factor=10, cycle_momentum=False,
    )
    best = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total = torch.zeros((), device=dev)
        for idx in torch.randperm(len(labels), device=dev).split(args.batch):
            x = prepare(images[idx], args.size, True, args.aligned)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                output = model(x)
                loss = F.cross_entropy(output[:, :8], labels[idx], reduction="none", label_smoothing=args.smoothing)
                if args.arch == "detail":
                    loss += 0.25 * F.smooth_l1_loss(output[:, 8:], geometry[idx], reduction="none").mean(1)
                loss = (loss * weights[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            total += loss.detach() * len(idx)
        logits = validate(model, valid, args.size, args.batch)[0]
        metrics = summarize(truth, logits.argmax(1), names)
        acc, f1 = metrics["accuracy"], metrics["macro_f1"]
        score = 0.85 * acc + 0.15 * f1
        cm = metrics["confusion_matrix"]
        history.append(dict(epoch=epoch, loss=total.item()/len(labels), accuracy=acc, macro_f1=f1,
                            score=score, seconds=time.monotonic()-start, confusion_matrix=cm))
        save_json(out / "history.json", history)
        print(f"{args.run} {epoch:02} loss={history[-1]['loss']:.4f} acc={acc:.4f} f1={f1:.4f} "
              f"dead>live={cm[1][4]} resin<>live={cm[7][4]+cm[4][7]} {history[-1]['seconds']:.1f}s", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "best.pt")
            save_json(out / "valid.json", dict(metrics, epoch=epoch, score=score))
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=True))
    logits = validate(model, valid, args.size, args.batch, ((), (3,), (2,), (2, 3)))
    np.save(out / "valid_logits.npy", logits)
    save_json(out / "valid_flips.json", summarize(truth, logits.mean(0).argmax(1), names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--arch", choices=[*WEIGHTS, "detail"], default="r18")
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, default=0.00032)
    parser.add_argument("--head-lr", type=float, default=0.002)
    parser.add_argument("--balance", type=float, default=0.18)
    parser.add_argument("--tiny-weight", type=float, default=0.6)
    parser.add_argument("--smoothing", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())
