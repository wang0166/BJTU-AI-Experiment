"""FIG-07 ResNet18 调参敏感性（任务 7.2，C 的 10 组受控实验）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common import C_RUNS, RESNET, VGG, panel_label, save_fig, save_table, setup

# (目录名, 图上标签, 因子类别)
GROUPS = [
    ("resnet18_baseline", "基线（ReLU，SGD 0.05）", "baseline"),
    ("r18_sgd_lr_010", "SGD 学习率 0.10", "lr"),
    ("r18_sgd_lr_003", "SGD 学习率 0.03", "lr"),
    ("r18_sgd_lr_001", "SGD 学习率 0.01", "lr"),
    ("r18_adamw_lr_0001", "AdamW + LR 0.001（组合）", "optimizer"),
    ("r18_width_32", "基础宽度 32", "architecture"),
    ("r18_three_stages", "残差阶段 3 个", "architecture"),
    ("r18_gelu", "激活 GELU", "activation"),
    ("r18_silu", "激活 SiLU", "activation"),
]

FACTOR_COLOR = {
    "baseline": VGG,
    "lr": "#56B4E9",
    "optimizer": "#E69F00",
    "architecture": "#009E73",
    "activation": RESNET,
}


def collect(run_dir: Path, label: str, factor: str) -> dict:
    res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return {"run": run_dir.name, "label": label, "factor": factor,
            "best_epoch": res["best_epoch"],
            "val_acc": res["validation_accuracy"], "val_mf1": res["validation_macro_f1"],
            "params": cfg.get("model", {}).get("parameter_count", res.get("parameter_count"))}


def main() -> None:
    setup()
    rows = [collect(C_RUNS / name, label, factor) for name, label, factor in GROUPS]
    df = pd.DataFrame(rows).sort_values("val_mf1").reset_index(drop=True)
    best_row = df.loc[df["val_mf1"].idxmax()]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    colors = [FACTOR_COLOR[f] for f in df["factor"]]

    for ax, col, title, letter, offset in (
        (axes[0], "val_mf1", "验证集 Macro-F1", "a", -0.30),
        (axes[1], "val_acc", "验证集准确率", "b", -0.06),
    ):
        bars = ax.barh(df["label"], df[col], color=colors, height=0.62)
        for bar, value in zip(bars, df[col]):
            ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.2%}", va="center", fontsize=7.5)
        ax.set_xlim(0.55, 0.92)
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)
        panel_label(ax, letter, x=offset, y=1.06)

    # 图例放到图外右侧（用 handels 从柱自动生成），脚注用 fig.text
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FACTOR_COLOR.values()]
    fig.legend(handles=handles, labels=list(FACTOR_COLOR.keys()),
               loc="lower center", bbox_to_anchor=(0.5, 0.00), ncol=5,
               frameon=False, fontsize=7.5, title="因子类别", title_fontsize=7.8)

    fig.text(0.01, -0.08,
             f"注：共 9 组（基线 + 8 组受控），C 原始记录（seed 20261122 等），测试集未参与。"
             f"最优为 {best_row['label']}（Macro-F1 {best_row['val_mf1']:.2%}）；"
             f"AdamW 为「优化器+学习率」组合实验，不能只归因于优化器。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.0, rect=[0, 0.12, 1, 1])
    save_fig(fig, "fig07_resnet_sensitivity")
    save_table(df, "t07_resnet_sensitivity")


if __name__ == "__main__":
    main()
