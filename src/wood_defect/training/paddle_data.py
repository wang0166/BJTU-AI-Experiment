"""Read the frozen manifest using Paddle datasets and image transforms."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import paddle
from PIL import Image
from paddle.vision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ManifestDataset(paddle.io.Dataset):
    def __init__(self, dataset_dir: str | Path, split: str, augmentation: str = "none"):
        super().__init__()
        if split not in {"train", "valid"}:
            raise ValueError("Training accepts train and valid only")
        self.dataset_dir = Path(dataset_dir)
        with (self.dataset_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No {split} rows in manifest")
        self.targets = [int(row["class_id"]) for row in self.rows]
        ops = []
        if split == "train" and augmentation == "conservative":
            ops = [T.RandomHorizontalFlip(), T.RandomRotation(15), T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02)]
        elif augmentation not in {"none", "conservative"}:
            raise ValueError("Unsupported augmentation for Paddle VGG")
        self.transform = T.Compose([*ops, T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.dataset_dir / row["crop_path"]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, np.int64(row["class_id"])


def build_dataloaders(dataset_dir, *, batch_size, augmentation, seed, num_workers):
    paddle.seed(seed)
    if sys.platform == "win32":
        num_workers = 0  # Paddle's Windows DataLoader does not support worker processes.
    train = ManifestDataset(dataset_dir, "train", augmentation)
    valid = ManifestDataset(dataset_dir, "valid")
    train_loader = paddle.io.DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, return_list=True)
    valid_loader = paddle.io.DataLoader(valid, batch_size=batch_size, shuffle=False, num_workers=num_workers, return_list=True)
    return train_loader, valid_loader, train, valid


def compute_class_weights(targets, num_classes=8):
    counts = Counter(targets)
    if set(counts) != set(range(num_classes)):
        raise ValueError("All classes must appear in training data")
    return paddle.to_tensor([len(targets) / (num_classes * counts[i]) for i in range(num_classes)], dtype="float32")
