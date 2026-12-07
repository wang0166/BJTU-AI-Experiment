"""Load the frozen RGB crops without modifying their manifest or split."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import paddle
from PIL import Image, ImageEnhance

DATA_FILES = ("manifest.csv", "group_split.csv", "class_mapping.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_manifest(root):
    root = Path(root).resolve()
    names_by_id = {
        row["id"]: row["name"]
        for row in json.loads((root / "class_mapping.json").read_text("utf-8"))["classes"]
    }
    if set(names_by_id) != set(range(8)):
        raise ValueError("Frozen label IDs must be 0 through 7")
    groups = read_rows(root / "group_split.csv")
    assignments = {row["source_group"]: row["split"] for row in groups}
    if len(assignments) != len(groups) or Counter(assignments.values()) != {"train": 57, "valid": 12, "test": 12}:
        raise ValueError("Frozen source groups changed or overlap")
    splits = {name: [] for name in ("train", "valid", "test")}
    seen = set()
    for row in read_rows(root / "manifest.csv"):
        split, label = row["split"], int(row["class_id"])
        path = Path(row["crop_path"])
        if (
            path.is_absolute() or ".." in path.parts or path.parts[:1] != (split,)
            or row["crop_path"] in seen
            or assignments.get(row["source_group"]) != split
            or names_by_id.get(label) != row["class_name"]
        ):
            raise ValueError(f"Manifest row conflicts with frozen data: {path}")
        seen.add(row["crop_path"])
        splits[split].append(row)
    if {name: len(rows) for name, rows in splits.items()} != {"train": 6319, "valid": 1445, "test": 1370}:
        raise ValueError("Unexpected counts for dataset-v1")
    if any({int(row["class_id"]) for row in rows} != set(range(8)) for rows in splits.values()):
        raise ValueError("A frozen split no longer covers all eight classes")
    return [names_by_id[i] for i in range(8)], splits, {name: digest(root / name) for name in DATA_FILES}


def augment(image, config, rng):
    if rng.random() < config["horizontal_flip"]:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    degrees = config["rotation_degrees"]
    image = image.rotate(float(rng.uniform(-degrees, degrees)), resample=Image.Resampling.NEAREST)
    jitter = config["color_jitter"]
    factors = [float(rng.uniform(1 - jitter[key], 1 + jitter[key])) for key in ("brightness", "contrast", "saturation")]
    hue = int(float(rng.uniform(-jitter["hue"], jitter["hue"])) * 255)
    enhancers = (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
    for operation in rng.permutation(4):
        if operation < 3:
            image = enhancers[operation](image).enhance(factors[operation])
        else:
            hsv = np.array(image.convert("HSV"))
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + hue) % 256
            image = Image.frombytes("HSV", image.size, hsv.tobytes()).convert("RGB")
    return image


class Crops(paddle.io.Dataset):
    def __init__(self, root, rows, config, *, training=False):
        super().__init__()
        self.root, self.rows = Path(root), rows
        self.mean = np.asarray(config["normalization"]["mean"], dtype="float32")[:, None, None]
        self.std = np.asarray(config["normalization"]["std"], dtype="float32")[:, None, None]
        self.augmentation = config["augmentation"] if training else None
        self.seed = config["seed"]
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["crop_path"]) as raw:
            image = raw.convert("RGB")
        if image.size != (224, 224):
            raise ValueError(f"Expected 224x224 RGB crop: {row['crop_path']}")
        if self.augmentation is not None:
            image = augment(image, self.augmentation, np.random.default_rng([self.seed, self.epoch, index]))
        chw = np.asarray(image, dtype="float32").transpose(2, 0, 1) / 255
        return (chw - self.mean) / self.std, np.int64(row["class_id"])


class EpochBatches(paddle.io.BatchSampler):
    """Epoch seed makes sample order reproducible after a restart."""

    def __init__(self, dataset, batch_size, shuffle):
        super().__init__(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        self.source, self.size, self.random_order = dataset, batch_size, shuffle

    def __iter__(self):
        size = len(self.source)
        order = list(range(size))
        if self.random_order:
            order = np.random.default_rng([self.source.seed, self.source.epoch]).permutation(size).tolist()
        for start in range(0, size, self.size):
            yield order[start:start + self.size]


def loader(dataset, config, *, training=False):
    return paddle.io.DataLoader(
        dataset, batch_sampler=EpochBatches(dataset, config["batch_size"], training),
        num_workers=config["workers"], return_list=True,
    )
