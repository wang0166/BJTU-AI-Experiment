"""FIG-03 ResNet18 训练/验证曲线（任务 7.1，C 提供的 10 组受控 + D 复建最终版）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common import ACCENT, C_RUNS, HANDOFF, RESNET, VGG, panel_label, save_fig, save_table, setup

# 画 4 条有代表性的：基线 / 学习率 0.01 / SiLU 选型 / D 复建最终版
RUNS = [
    ("resnet18_baseline", "基线（ReLU，SGD 0.05）", VGG, "C"),
    ("r18_sgd_lr_001", "学习率 0.01（ReLU）", "#56B4E9", "C"),
    ("r18_silu", "SiLU（C 选型运行，seed 20261122）", RESNET, "C"),
]
RECREATED = HANDOFF / "recreated_resnet" / "r18_silu_seed_20261122_recreated"


def load(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "history.csv")


def best(run_dir: Path) -> int:
    return int(json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["best_epoch"])


def main() -> None:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    rows = []
    for name, label, color, owner in RUNS:
        hist = load(C_RUNS / name)
        b = best(C_RUNS / name)
        axes[0].plot(hist["epoch"], hist["valid_loss"], color=color, lw=1.6, label=label)
        axes[1].plot(hist["epoch"], hist["valid_accuracy"], color=color, lw=1.6, label=label)
        axes[0].scatter([b], [hist.loc[hist["epoch"] == b, "valid_loss"].iloc[0]], s=18, color=color, zorder=5)
        axes[1].scatter([b], [hist.loc[hist["epoch"] == b, "valid_accuracy"].iloc[0]], s=18, color=color, zorder=5)
        rows.append({"run": name, "owner": owner, "best_epoch": b,
                     "valid_loss": round(float(hist.loc[hist["epoch"] == b, "valid_loss"].iloc[0]), 4),
                     "valid_accuracy": round(float(hist.loc[hist["epoch"] == b, "valid_accuracy"].iloc[0]), 4),
                     "valid_macro_f1": round(float(hist.loc[hist["epoch"] == b, "valid_macro_f1"].iloc[0]), 4)})

    # D 复建最终版（用于正式测试的那个权重）
    rec = load(RECREATED)
    rec_b = best(RECREATED)
    axes[0].plot(rec["epoch"], rec["valid_loss"], color=ACCENT, lw=1.6, ls="--",
                 label="D 复建最终版（SiLU，seed 20261122）")
    axes[1].plot(rec["epoch"], rec["valid_accuracy"], color=ACCENT, lw=1.6, ls="--",
                 label="D 复建最终版（SiLU，seed 20261122）")
    axes[0].scatter([rec_b], [rec.loc[rec["epoch"] == rec_b, "valid_loss"].iloc[0]], s=18, color=ACCENT, zorder=5)
    axes[1].scatter([rec_b], [rec.loc[rec["epoch"] == rec_b, "valid_accuracy"].iloc[0]], s=18, color=ACCENT, zorder=5)
    rows.append({"run": "r18_silu_seed_20261122_recreated", "owner": "D", "best_epoch": rec_b,
                 "valid_loss": round(float(rec.loc[rec["epoch"] == rec_b, "valid_loss"].iloc[0]), 4),
                 "valid_accuracy": round(float(rec.loc[rec["epoch"] == rec_b, "valid_accuracy"].iloc[0]), 4),
                 "valid_macro_f1": round(float(rec.loc[rec["epoch"] == rec_b, "valid_macro_f1"].iloc[0]), 4)})

    for ax, ylabel, title, letter in ((axes[0], "验证集损失", "损失", "a"), (axes[1], "验证集准确率", "准确率", "b")):
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"ResNet18 {title}曲线（4 组代表运行）")
        ax.grid(axis="x", visible=False)
        panel_label(ax, letter, x=-0.13)
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.2)

    fig.text(0.01, -0.06,
             "注：圆点 = 该运行的最佳 epoch（baseline 10 / lr0.01 56 / SiLU 52 / D 复建 16）。"
             "D 复建版早停于第 26 轮，验证准确率 74.1%、Macro-F1 0.651，明显低于 C 原始 SiLU 的 81.0% / 0.734，"
             "C 在交接说明中已指出无法确认两者代码与配置完全一致。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig03_resnet_curves")
    save_table(pd.DataFrame(rows), "t03_resnet_curve_summary")


if __name__ == "__main__":
    main()
