"""FIG-10 每类 Precision / Recall / F1（任务 7.3）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from common import HANDOFF, panel_label, save_fig, save_table, setup

FINAL = HANDOFF / "final_test"
METRIC_STYLE = [("precision", "Precision", "#56B4E9"), ("recall", "Recall", "#009E73"),
                ("f1", "F1", "#CC79A7")]


def main() -> None:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    rows = []
    for ax, (key, model_name, letter, x_offset) in zip(
        axes, (("vgg11_bn", "VGG11-BN", "a", -0.13), ("resnet18", "ResNet18", "b", -0.05))
    ):
        metrics = json.loads((FINAL / f"{key}_metrics.json").read_text(encoding="utf-8"))
        per_class = pd.DataFrame(metrics["per_class"]).sort_values("support", ascending=False)
        x = range(len(per_class))
        width = 0.27
        for offset, (column, label, color) in zip((-width, 0.0, width), METRIC_STYLE):
            ax.bar([i + offset for i in x], per_class[column], width, color=color, label=label)
        ax.set_xticks(list(x))
        ax.set_xticklabels(per_class["class_name"], rotation=30, ha="right", fontsize=7.4)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{model_name}（Macro-F1 {metrics['macro_f1']:.4f}）")
        ax.grid(axis="x", visible=False)
        panel_label(ax, letter, x=x_offset, y=1.05)
        handles = ax.get_legend_handles_labels()
        for row in per_class.itertuples():
            rows.append({"model": key, "class_name": row.class_name, "support": row.support,
                         "precision": round(row.precision, 4), "recall": round(row.recall, 4), "f1": round(row.f1, 4)})
    axes[0].set_ylabel("得分")
    fig.legend(*handles, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, -0.17, "注：类别按测试集样本量降序排列；支撑样本数见 tables/t10_per_class_metrics.csv。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig10_per_class_metrics")
    save_table(pd.DataFrame(rows), "t10_per_class_metrics")


if __name__ == "__main__":
    main()
