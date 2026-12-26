"""Build small, reproducible AI Studio project and model upload folders."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "aistudio_release"
PROJECT = OUTPUT / "project"
MODEL = OUTPUT / "model"
WEIGHTS = (
    "experiments_paddle/d_r18_unweighted_ce/best.pdparams",
    "experiments_paddle/vgg_t03_adamw/best.pdparams",
)


def copy_file(relative: str, destination: Path) -> None:
    source = ROOT / relative
    if not source.is_file():
        raise FileNotFoundError(source)
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree(relative: str, destination: Path) -> None:
    source = ROOT / relative
    if not source.is_dir():
        raise FileNotFoundError(source)
    shutil.copytree(
        source,
        destination / relative,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "*.pdparams", "*.pdstate"),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Remove or rename existing release folder first: {OUTPUT}")
    PROJECT.mkdir(parents=True)
    MODEL.mkdir(parents=True)

    for relative in ("README.md", "pyproject.toml", "requirements-paddle.txt", "requirements-paddle-gpu.txt", "requirements-paddle-analysis.txt"):
        copy_file(relative, PROJECT)
    for relative in ("src", "scripts", "configs", "experiments_paddle", "docs"):
        copy_tree(relative, PROJECT)
    for name in ("manifest.csv", "group_split.csv", "class_mapping.json", "source_group_audit.csv", "freeze_info.json"):
        copy_file(f"processed/dataset-v1/{name}", PROJECT)

    checksums = []
    for relative in WEIGHTS:
        copy_file(relative, PROJECT)
        copy_file(relative, MODEL)
        checksums.append(f"{sha256(ROOT / relative)}  {relative}")
    for destination in (PROJECT, MODEL):
        (destination / ".gitattributes").write_text("*.pdparams filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
        (destination / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    project_readme = PROJECT / "README.md"
    project_readme.write_text(
        "# AI Studio 项目发布包\n\n"
        "此发布包包含 PaddlePaddle 代码、正式实验结果、报告、数据划分清单和两份最终最佳权重。"
        "原始图片、裁剪图片以及迁移前的 PyTorch 运行记录未包含在内。"
        "运行训练前，需按下文说明准备 `processed/dataset-v1/` 中的裁剪图片。\n\n"
        + project_readme.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    copy_file("processed/dataset-v1/class_mapping.json", MODEL)
    (MODEL / "README.md").write_text(
        "# 木材表面缺陷八分类 PaddlePaddle 模型\n\n"
        "包含 ResNet18 和 VGG11-BN 的最终最佳权重，使用 Git LFS 存储。"
        "模型结构、训练配置、数据来源及测试结果见项目仓库。\n\n"
        "- `experiments_paddle/d_r18_unweighted_ce/best.pdparams`：ResNet18\n"
        "- `experiments_paddle/vgg_t03_adamw/best.pdparams`：VGG11-BN\n"
        "- `processed/dataset-v1/class_mapping.json`：类别编号映射\n\n"
        "训练图片不随模型发布。数据来源和许可证见项目仓库的 `docs/references.md`。\n",
        encoding="utf-8",
    )
    print(f"Prepared {PROJECT} and {MODEL}")


if __name__ == "__main__":
    main()
