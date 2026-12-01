"""FIG-08 VGG11-BN 六组实验调参敏感性（任务 7.2）。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import ACCENT, EXPERIMENTS, VGG, panel_label, save_fig, save_table, setup

FACTOR_CN = {
    "baseline": "基线",
    "learning_rate": "学习率",
    "optimizer": "优化器",
    "label_smoothing": "Label smoothing",
    "imbalance_strategy": "类别不平衡",
}


def labels() -> dict[str, str]:
    """把实验矩阵里的因子变化翻译成图上的可读标签。"""
    matrix = pd.read_csv(EXPERIMENTS / "experiment_matrix.csv")
    out = {}
    for row in matrix.itertuples():
        if row.factor == "baseline":
            out[row.experiment_id] = "基线（SGD 0.05，加权 CE）"
        elif row.factor == "optimizer":
            out[row.experiment_id] = "优化器：SGD → AdamW 0.001"
        elif row.factor == "imbalance_strategy":
            out[row.experiment_id] = "加权 CE → 普通 CE"
        else:
            name = FACTOR_CN.get(row.factor, row.factor)
            out[row.experiment_id] = f"{name} {row.baseline_value} → {row.experiment_value}"
    return out


def main() -> None:
    setup()
    registry = pd.read_csv(EXPERIMENTS / "experiment_registry.csv")
    registry = registry[registry["test_status"] == "not_evaluated"].copy()
    registry["label"] = registry["experiment_id"].map(labels())
    registry = registry.sort_values("val_macro_f1").reset_index(drop=True)
    best_id = registry.loc[registry["val_macro_f1"].idxmax(), "experiment_id"]
    colors = [ACCENT if eid == best_id else VGG for eid in registry["experiment_id"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, column, title, letter, offset in (
        (axes[0], "val_macro_f1", "验证集 Macro-F1", "a", -0.44),
        (axes[1], "val_accuracy", "验证集准确率", "b", -0.08),
    ):
        bars = ax.barh(registry["label"], registry[column], color=colors, height=0.6)
        for bar, value in zip(bars, registry[column]):
            ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.2%}", va="center", fontsize=7.5)
        ax.set_xlim(0.6, 0.87)
        ax.set_xlabel("得分")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        panel_label(ax, letter, x=offset, y=1.06)

    fig.text(0.01, -0.05, "注：6 组均为从零训练、GAP 头、seed 20261127，测试集未参与；绿色为 Macro-F1 最优的 t05（普通 CE）；"
                          "横轴自 0.60 起（为放大差异，非零点截断）。", fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig08_vgg_sensitivity")

    out = registry[
        ["experiment_id", "label", "optimizer", "learning_rate", "label_smoothing", "imbalance_strategy",
         "best_epoch", "stopping_epoch", "val_accuracy", "val_macro_f1", "train_time_seconds", "peak_gpu_memory_mb"]
    ].copy()
    save_table(out, "t08_vgg_sensitivity")
    print(f"  最佳：{best_id}  Macro-F1={registry['val_macro_f1'].max():.4f}")


if __name__ == "__main__":
    main()
