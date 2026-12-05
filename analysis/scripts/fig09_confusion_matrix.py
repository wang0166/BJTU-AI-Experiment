"""FIG-09 最终模型混淆矩阵（任务 7.3）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from common import HANDOFF, panel_label, save_fig, save_table, setup

FINAL = HANDOFF / "final_test"


def top_pairs(matrix: np.ndarray, names: list[str], k: int = 4) -> list[dict]:
    rows = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i != j and matrix[i, j] > 0:
                rows.append({"true": names[i], "pred": names[j], "count": int(matrix[i, j]),
                             "share_of_true": matrix[i, j] / matrix[i].sum()})
    rows.sort(key=lambda item: item["count"], reverse=True)
    return rows[:k]


def main() -> None:
    setup()
    names = [item["class_name"] for item in
             json.loads((FINAL / "vgg11_bn_metrics.json").read_text(encoding="utf-8"))["per_class"]]
    models = [("vgg11_bn", "VGG11-BN", "a"), ("resnet18", "ResNet18", "b")]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    pair_rows = []
    for ax, (key, model_name, letter) in zip(axes, models):
        metrics = json.loads((FINAL / f"{key}_metrics.json").read_text(encoding="utf-8"))
        matrix = np.array(metrics["confusion_matrix"])
        title = f"{model_name}（测试准确率 {metrics['accuracy']:.2%}）"
        row_sum = np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
        norm = matrix / row_sum

        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "#2F343A")
        off = matrix.astype(float).copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(off.argmax(), off.shape)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#D55E00", lw=1.3))
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=50, ha="right", fontsize=6.8)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(title)
        ax.grid(False)
        panel_label(ax, letter, x=-0.30, y=1.03)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).set_label("按真实类归一化", fontsize=7.5)
        for item in top_pairs(matrix, names):
            pair_rows.append({"model": key, **item})

    fig.tight_layout(w_pad=1.6)
    fig.text(0.01, -0.10, "注：数字为样本数，颜色按真实类归一化；橙框 = 该模型计数最大的非对角单元。"
                          "VGG11-BN 计数最大的是 Dead knot→Live Knot（62），归一化最高的是 Knot missing→Dead knot（12/17）；"
                          "ResNet18 计数最大的是 Live Knot→Knot with crack（111）。", fontsize=7, color="#6B7280")
    save_fig(fig, "fig09_confusion_matrix")
    save_table(pd.DataFrame(pair_rows), "t09_confusion_pairs")


if __name__ == "__main__":
    main()
