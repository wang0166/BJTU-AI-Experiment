"""成员 E 图表脚本的公共配置、配色与输入路径。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ANALYSIS = SCRIPTS.parent
REPO = ANALYSIS.parent
DATA = REPO / "processed" / "dataset-v1"
EXPERIMENTS = REPO / "experiments"
HANDOFF = REPO.parent / "木材缺陷分类最终交接_20261130"
C_RUNS = REPO.parent / "member-C-to-E_20261202"
FIGDIR = ANALYSIS / "figures"
TABDIR = ANALYSIS / "tables"

# 色盲友好配色（Okabe-Ito 变体），全篇统一：VGG 蓝 / ResNet 橙 / 基线灰
VGG = "#0072B2"
RESNET = "#D55E00"
BASE = "#7F7F7F"
ACCENT = "#009E73"
LIGHT = "#56B4E9"
GRID = "#E3E5E8"


def setup() -> None:
    """统一字体、字号、网格与导出参数。"""
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "axes.edgecolor": "#4B5058",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
        }
    )
    FIGDIR.mkdir(parents=True, exist_ok=True)
    TABDIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    """同时导出 svg（主）与 300dpi png（备用）。"""
    for suffix in ("svg", "png"):
        path = FIGDIR / f"{stem}.{suffix}"
        fig.savefig(path)
        print(f"  figure -> {path.relative_to(ANALYSIS)}")
    plt.close(fig)


def save_table(df: pd.DataFrame, stem: str) -> None:
    path = TABDIR / f"{stem}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  table  -> {path.relative_to(ANALYSIS)}")


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=10,
            fontweight="bold", color="#2F343A")


def class_names() -> list[str]:
    import json

    data = json.loads((DATA / "class_mapping.json").read_text(encoding="utf-8"))
    return [item["name"] for item in data["classes"]]
