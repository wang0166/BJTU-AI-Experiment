"""Manifest-driven datasets and split-safe data loading."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ManifestDataset(Dataset[tuple[torch.Tensor, int]]):
    """Read one accepted split directly from ``manifest.csv``."""

    def __init__(self, dataset_dir: str | Path, split: str, transform: Any) -> None:
        if split not in {"train", "valid", "test"}:
            raise ValueError("split must be train, valid, or test")
        self.dataset_dir = Path(dataset_dir)
        with (self.dataset_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"manifest contains no rows for split {split!r}")
        self.split = split
        self.transform = transform
        self.targets = [int(row["class_id"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(self.dataset_dir / row["crop_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_id"])


def build_transform(augmentation: str, *, train: bool) -> transforms.Compose:
    operations: list[Any] = []
    if train and augmentation == "conservative":
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            ]
        )
    elif train and augmentation == "strong":
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.RandAugment(num_ops=2, magnitude=7),
            ]
        )
    elif augmentation not in {"none", "conservative", "strong"}:
        raise ValueError("augmentation must be none, conservative, or strong")
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    dataset_dir: str | Path,
    *,
    batch_size: int,
    augmentation: str,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, ManifestDataset, ManifestDataset]:
    """Build train/validation loaders only; test is deliberately excluded."""

    train_dataset = ManifestDataset(
        dataset_dir, "train", build_transform(augmentation, train=True)
    )
    valid_dataset = ManifestDataset(
        dataset_dir, "valid", build_transform("none", train=False)
    )
    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common
    )
    valid_loader = DataLoader(valid_dataset, shuffle=False, **common)
    return train_loader, valid_loader, train_dataset, valid_dataset


def compute_class_weights(targets: list[int], num_classes: int = 8) -> torch.Tensor:
    """Return balanced CE weights ``N / (K * n_c)`` from training labels only."""

    counts = Counter(targets)
    if set(counts) != set(range(num_classes)):
        raise ValueError("training targets must cover every class")
    total = len(targets)
    return torch.tensor(
        [total / (num_classes * counts[class_id]) for class_id in range(num_classes)],
        dtype=torch.float32,
    )
