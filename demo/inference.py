"""Local CPU inference for the two frozen wood-defect classifiers.

The final PaddlePaddle checkpoints are ``.pdparams`` files whose payload is a
plain ``dict[str, numpy.ndarray]``.  So that the demo can run without a
PaddlePaddle installation, this module rebuilds the exact architectures from
``src/wood_defect/paddle_pipeline/models.py`` with PyTorch and maps Paddle's
state-dict keys (BatchNorm ``_mean`` / ``_variance``) to PyTorch names.

Only inference is performed here.  The frozen checkpoints, configs and
published evaluation records are read as-is and never modified.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import pickle
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PADDLE_ROOT = ROOT / "experiments_paddle"
FREEZE_RECORD = PADDLE_ROOT / "final_freeze.json"
SAMPLE_DIR = ROOT / "docs" / "figures" / "member_e_spotcheck"

FAMILY_ORDER = ("resnet18", "vgg11_bn")
FAMILY_TITLES = {"resnet18": "ResNet18", "vgg11_bn": "VGG11-BN"}
INPUT_SIZE = 224
NUM_CLASSES = 8

# UI-only Chinese labels.  The authoritative class names remain the English
# names from the frozen class mapping / final test records.
CLASS_ZH = {
    "Crack": "裂纹",
    "Dead knot": "死节",
    "Knot missing": "缺节",
    "Knot with crack": "带裂纹节",
    "Live Knot": "活节",
    "Marrow": "髓心",
    "Quartzity": "石英质",
    "Resin": "树脂",
}

# One 224x224 crop sits in the upper-left corner of each 456x256 cell of the
# reproducible member-E contact sheets (4 columns x 5 rows).
SHEET_COLUMNS = 4
SHEET_CELL_WIDTH = 456
SHEET_CELL_HEIGHT = 256
SHEET_TITLE_HEIGHT = 24
SHEET_TILE_SIZE = 224

# One reviewed final-test crop per class, used only to populate the demo's
# example gallery.  These images are not used for model selection or metrics.
DEMO_SAMPLE_IDS = {
    0: "0-08",
    1: "1-02",
    2: "2-14",
    3: "3-14",
    4: "4-04",
    5: "5-05",
    6: "6-07",
    7: "7-04",
}


# ---------------------------------------------------------------------------
# PyTorch mirrors of the PaddlePaddle architectures
# ---------------------------------------------------------------------------

def _conv(in_channels: int, out_channels: int, kernel: int, *, stride: int = 1,
          padding: int = 0, bias: bool = False) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=padding, bias=bias)


def _bn(channels: int) -> nn.BatchNorm2d:
    # Paddle used epsilon=1e-5.  Momentum only affects training, not inference.
    return nn.BatchNorm2d(channels, eps=1e-5, momentum=0.9)


def _activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[name]()


class VGG11BN(nn.Module):
    """Mirror of ``src/wood_defect/paddle_pipeline/models.py::VGG11BN``."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.5) -> None:
        super().__init__()
        channels = 3
        layers: list[nn.Module] = []
        for item in (64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"):
            if item == "M":
                layers.append(nn.MaxPool2d(2, stride=2))
            else:
                # Paddle's VGG convolutions carry a bias even before BatchNorm.
                layers.extend((_conv(channels, item, 3, padding=1, bias=True), _bn(item), nn.ReLU()))
                channels = int(item)
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


class BasicBlock(nn.Module):
    """Mirror of the project's Paddle BasicBlock (two 3x3 convolutions)."""

    def __init__(self, in_channels: int, channels: int, stride: int, activation_name: str) -> None:
        super().__init__()
        self.conv1 = _conv(in_channels, channels, 3, padding=1, stride=stride)
        self.bn1 = _bn(channels)
        self.activation = _activation(activation_name)
        self.conv2 = _conv(channels, channels, 3, padding=1)
        self.bn2 = _bn(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                _conv(in_channels, channels, 1, stride=stride), _bn(channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.activation(self.bn1(self.conv1(x)))
        return self.activation(self.bn2(self.conv2(out)) + identity)


class ResNet18(nn.Module):
    """Mirror of ``src/wood_defect/paddle_pipeline/models.py::ResNet18``."""

    def __init__(self, num_classes: int = NUM_CLASSES, base_width: int = 64,
                 stage_count: int = 4, activation_name: str = "relu") -> None:
        super().__init__()
        if not isinstance(base_width, int) or base_width < 1 or not 1 <= stage_count <= 5:
            raise ValueError("Invalid residual stage count or width")
        self.conv1 = _conv(3, base_width, 7, padding=3, stride=2)
        self.bn1 = _bn(base_width)
        self.activation = _activation(activation_name)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        incoming = base_width
        stages = []
        for index in range(stage_count):
            width = base_width * 2**index
            stages.append(nn.Sequential(
                BasicBlock(incoming, width, 1 if index == 0 else 2, activation_name),
                BasicBlock(width, width, 1, activation_name),
            ))
            incoming = width
        self.stages = nn.ModuleList(stages)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(incoming, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.activation(self.bn1(self.conv1(x))))
        for stage in self.stages:
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


# ---------------------------------------------------------------------------
# Frozen checkpoint loading
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    experiment_id: str
    config: dict[str, Any]
    checkpoint: Path
    mean: np.ndarray
    std: np.ndarray
    test_accuracy: float | None
    test_macro_f1: float | None
    checkpoint_display: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_paddle_state_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"模型权重不存在：{path}。请按 README 执行 git lfs pull 获取最终权重"
        )
    with path.open("rb") as stream:
        head = stream.read(64)
        stream.seek(0)
        if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(
                f"{path.name} 还是 Git LFS 指针。请在仓库根目录执行 "
                "git lfs pull --include=\"experiments_paddle/**/*.pdparams\""
            )
        payload = pickle.load(stream)
    # Handle the optional wrapper used by paddle_checkpoint.py as well.
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        payload = payload["state_dict"]
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"无法解析权重文件：{path}")
    return payload


def _to_torch_state_dict(raw: dict[str, Any]) -> dict[str, torch.Tensor]:
    mapped: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        # Paddle appends internal name metadata alongside the tensors.
        if key.endswith("@@"):
            continue
        if not isinstance(value, np.ndarray):
            raise ValueError(f"权重项 {key!r} 不是 NumPy 数组，无法转换为 PyTorch 推理")
        parts = key.split(".")
        if parts[-1] == "_mean":
            parts[-1] = "running_mean"
        elif parts[-1] == "_variance":
            parts[-1] = "running_var"
        # Paddle Linear stores weights as [in_features, out_features], while
        # torch.nn.Linear expects [out_features, in_features].
        if parts[-1] == "weight" and value.ndim == 2:
            value = value.T
        mapped[".".join(parts)] = torch.from_numpy(np.ascontiguousarray(value))
    return mapped


def _build_model(family: str, config: dict[str, Any]) -> nn.Module:
    model_config = config["model"]
    if model_config.get("model_name") != family:
        raise ValueError(f"配置中的模型类型与流水线不符：{model_config.get('model_name')!r} != {family!r}")
    num_classes = int(model_config.get("num_classes", NUM_CLASSES))
    if family == "resnet18":
        return ResNet18(
            num_classes=num_classes,
            base_width=int(model_config.get("base_width", 64)),
            stage_count=int(model_config.get("stage_count", 4)),
            activation_name=str(model_config.get("activation", "relu")),
        )
    if family == "vgg11_bn":
        if model_config.get("head_type", "gap") != "gap":
            raise ValueError("演示组件仅支持最终发布配置使用的 GAP 分类头")
        return VGG11BN(num_classes=num_classes, dropout=float(model_config.get("dropout", 0.5)))
    raise ValueError(f"未知模型：{family!r}")


def _load_model(family: str, config: dict[str, Any], checkpoint: Path) -> nn.Module:
    model = _build_model(family, config)
    state = _to_torch_state_dict(_read_paddle_state_dict(checkpoint))
    # Paddle BatchNorm does not track a batch counter; PyTorch's buffer is inert
    # during inference, so a zero buffer completes the state dict.
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            state[f"{name}.num_batches_tracked"] = torch.zeros((), dtype=torch.long)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(f"{family} 权重与重建网络不匹配：{error}") from error
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _class_names_from_test_result(family: str) -> list[str] | None:
    path = PADDLE_ROOT / "final_test" / family / "test_result.json"
    if not path.is_file():
        return None
    rows = sorted(_read_json(path).get("per_class", []), key=lambda row: row["class_id"])
    if len(rows) != NUM_CLASSES:
        return None
    return [row["class_name"] for row in rows]


def _load_model_specs() -> tuple[list[ModelSpec], list[str]]:
    freeze = _read_json(FREEZE_RECORD)
    entries = {entry["model"]: entry for entry in freeze["models"]}
    specs: list[ModelSpec] = []
    classes: list[str] | None = None
    for family in FAMILY_ORDER:
        if family not in entries:
            raise ValueError(f"final_freeze.json 缺少 {family} 的冻结记录")
        entry = entries[family]
        config = _read_json(PADDLE_ROOT / entry["config"])
        normalization = config["normalization"]
        mean = np.asarray(normalization["mean"], dtype=np.float32)[:, None, None]
        std = np.asarray(normalization["std"], dtype=np.float32)[:, None, None]
        test_result_path = PADDLE_ROOT / "final_test" / family / "test_result.json"
        test_result = _read_json(test_result_path) if test_result_path.is_file() else {}
        names = _class_names_from_test_result(family)
        if names is not None:
            if classes is None:
                classes = names
            elif classes != names:
                raise ValueError("两个模型的类别顺序不一致")
        specs.append(ModelSpec(
            key=family,
            title=FAMILY_TITLES[family],
            experiment_id=entry["experiment_id"],
            config=config,
            checkpoint=PADDLE_ROOT / entry["checkpoint"],
            mean=mean,
            std=std,
            test_accuracy=test_result.get("accuracy"),
            test_macro_f1=test_result.get("macro_f1"),
            checkpoint_display=f"experiments_paddle/{entry['checkpoint']}",
        ))
    if classes is None:
        classes = [
            "Crack", "Dead knot", "Knot missing", "Knot with crack",
            "Live Knot", "Marrow", "Quartzity", "Resin",
        ]
    return specs, classes


# ---------------------------------------------------------------------------
# Example images (single crops from the reviewed member-E contact sheets)
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=1)
def _sample_index() -> dict[str, dict[str, str]]:
    path = SAMPLE_DIR / "sample_index.csv"
    if not path.is_file():
        return {}
    return {row["sample_id"]: row for row in _read_csv(path)}


@lru_cache(maxsize=1)
def _review_index() -> dict[str, dict[str, str]]:
    path = SAMPLE_DIR / "review_log.csv"
    if not path.is_file():
        return {}
    return {row["sample_id"]: row for row in _read_csv(path)}


def build_sample_catalog() -> list[dict[str, Any]]:
    """Pick one clean single-crop example per class from the spot-check sheets."""
    rows = list(_sample_index().values())
    if not rows or not (SAMPLE_DIR / "class_0.jpg").is_file():
        return []
    review = _review_index()
    by_id = {row["sample_id"]: row for row in rows}
    by_class: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_class.setdefault(int(row["class_id"]), []).append(row)

    def is_clean(row: dict[str, str]) -> bool:
        return (
            not row.get("previous_flag")
            and review.get(row["sample_id"], {}).get("semantic_status")
            == "no_additional_issue_observed"
        )

    def rank(row: dict[str, str]) -> tuple[int, int, int]:
        reviewed = review.get(row["sample_id"], {})
        return (
            int(bool(row.get("previous_flag"))),
            int(reviewed.get("semantic_status") != "no_additional_issue_observed"),
            int(row["sample_id"].split("-")[-1]),
        )

    catalog = []
    for class_id in range(NUM_CLASSES):
        candidates = by_class.get(class_id, [])
        if not candidates:
            continue
        preferred = by_id.get(DEMO_SAMPLE_IDS.get(class_id, ""))
        if (
            preferred is not None
            and int(preferred["class_id"]) == class_id
            and is_clean(preferred)
        ):
            row = preferred
        else:
            row = min(candidates, key=rank)
        class_name = row["class_name"]
        catalog.append({
            "id": row["sample_id"],
            "class_id": class_id,
            "class_name": class_name,
            "class_name_zh": CLASS_ZH.get(class_name, class_name),
            "url": f"/api/samples/{row['sample_id']}",
            "crop_path": row["crop_path"],
            "split": row["crop_path"].split("/", 1)[0],
            "source_group": row["source_group"],
            "source_note": "示例为抽检图集中的单张裁剪块，仅作界面演示",
        })
    return catalog


@lru_cache(maxsize=64)
def sample_tile_bytes(sample_id: str) -> bytes:
    """Return the original 224x224 crop tile embedded in the class contact sheet."""
    rows = _sample_index()
    if sample_id not in rows:
        raise KeyError(sample_id)
    row = rows[sample_id]
    class_id = int(row["class_id"])
    try:
        position = int(sample_id.rsplit("-", 1)[1]) - 1
    except (IndexError, ValueError) as error:
        raise KeyError(sample_id) from error
    if not 0 <= position < SHEET_COLUMNS * 5:
        raise KeyError(sample_id)
    sheet_path = SAMPLE_DIR / f"class_{class_id}.jpg"
    if not sheet_path.is_file():
        raise FileNotFoundError(sheet_path)
    x = (position % SHEET_COLUMNS) * SHEET_CELL_WIDTH
    y = (position // SHEET_COLUMNS) * SHEET_CELL_HEIGHT + SHEET_TITLE_HEIGHT
    with Image.open(sheet_path) as sheet:
        sheet.load()
        if sheet.size != (SHEET_COLUMNS * SHEET_CELL_WIDTH, 5 * SHEET_CELL_HEIGHT):
            raise ValueError(f"抽检图尺寸发生变化：{sheet_path}")
        tile = sheet.crop((x, y, x + SHEET_TILE_SIZE, y + SHEET_TILE_SIZE))
    buffer = io.BytesIO()
    tile.convert("RGB").save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Predictor:
    """Load both frozen models once and score images in-process on CPU."""

    def __init__(self) -> None:
        self.specs, self.classes = _load_model_specs()
        self.models: dict[str, nn.Module] = {}
        for spec in self.specs:
            self.models[spec.key] = _load_model(spec.key, spec.config, spec.checkpoint)

    def info(self) -> dict[str, Any]:
        models = []
        for spec in self.specs:
            models.append({
                "key": spec.key,
                "title": spec.title,
                "experiment_id": spec.experiment_id,
                "parameter_count": sum(p.numel() for p in self.models[spec.key].parameters()),
                "test_accuracy": spec.test_accuracy,
                "test_macro_f1": spec.test_macro_f1,
                "checkpoint": spec.checkpoint_display,
                "input_size": [INPUT_SIZE, INPUT_SIZE],
            })
        return {
            "title": "木材表面缺陷八分类",
            "subtitle": "VGG11-BN / ResNet18 · PaddlePaddle 最终冻结权重",
            "classes": [
                {
                    "id": index,
                    "name": name,
                    "name_zh": CLASS_ZH.get(name, name),
                }
                for index, name in enumerate(self.classes)
            ],
            "models": models,
            "samples": build_sample_catalog(),
            "input_note": (
                "图片会转为 RGB，居中裁剪并缩放到 224×224，"
                "再按训练配置做 ImageNet 均值/方差归一化。"
            ),
            "runtime_note": (
                "依据 experiments_paddle/final_freeze.json 读取最终权重，"
                "在本地 CPU 上以 PyTorch 执行相同的网络结构。"
            ),
            "class_name_note": "中文类别名为界面辅助释义，类别英文名沿用冻结数据映射。",
        }

    @staticmethod
    def _prepare(image: Image.Image, spec: ModelSpec) -> tuple[torch.Tensor, Image.Image]:
        view = ImageOps.fit(
            image, (INPUT_SIZE, INPUT_SIZE), method=Image.Resampling.BICUBIC, centering=(0.5, 0.5)
        )
        array = np.asarray(view, dtype=np.float32).transpose(2, 0, 1) / 255.0
        array = (array - spec.mean) / spec.std
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).unsqueeze(0)
        return tensor, view

    def predict(self, image: Image.Image) -> dict[str, Any]:
        image = ImageOps.exif_transpose(image).convert("RGB")
        original_size = [image.width, image.height]
        results: list[dict[str, Any]] = []
        preview_jpeg: bytes | None = None
        total_start = time.perf_counter()
        for spec in self.specs:
            tensor, view = self._prepare(image, spec)
            if preview_jpeg is None:
                buffer = io.BytesIO()
                view.save(buffer, format="JPEG", quality=88)
                preview_jpeg = buffer.getvalue()
            start = time.perf_counter()
            with torch.inference_mode():
                logits = self.models[spec.key](tensor)
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            latency_ms = (time.perf_counter() - start) * 1000.0
            ranked = sorted(
                (
                    {
                        "class_id": index,
                        "class_name": name,
                        "class_name_zh": CLASS_ZH.get(name, name),
                        "probability": float(probabilities[index]),
                    }
                    for index, name in enumerate(self.classes)
                ),
                key=lambda item: item["probability"],
                reverse=True,
            )
            best = ranked[0]
            results.append({
                "key": spec.key,
                "title": spec.title,
                "experiment_id": spec.experiment_id,
                "predicted_id": best["class_id"],
                "predicted_class": best["class_name"],
                "predicted_class_zh": best["class_name_zh"],
                "confidence": best["probability"],
                "probabilities": ranked,
                "latency_ms": round(latency_ms, 2),
                "test_accuracy": spec.test_accuracy,
                "test_macro_f1": spec.test_macro_f1,
            })
        elapsed_ms = (time.perf_counter() - total_start) * 1000.0
        return {
            "image_width": original_size[0],
            "image_height": original_size[1],
            "predictions": results,
            "agreement": results[0]["predicted_id"] == results[1]["predicted_id"],
            "elapsed_ms": round(elapsed_ms, 2),
            "processed_preview": (
                "data:image/jpeg;base64," + base64.b64encode(preview_jpeg).decode("ascii")
                if preview_jpeg is not None else None
            ),
        }
