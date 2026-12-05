"""FIG-13 错误样本叠加图（任务 7.5）。

从预测 CSV 里挑最差错对，叠加原图 + 真实/预测标签 + softmax 置信度。
不跑前向，纯数据驱动。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from common import (
    DATA,
    HANDOFF,
    RESNET,
    VGG,
    panel_label,
    save_fig,
    save_table,
    setup,
)

# 挑 3 对最差错对（来自 t09_confusion_pairs.csv）：
# 1. VGG Dead knot → Live Knot (62 张，count 最大)
# 2. VGG Knot missing → Dead knot (归一化最差: 12/17, recall 17.6%)
# 3. R18 Live Knot → Knot with crack (111 张，count 最大)
CASES = [
    {"model": "vgg11_bn", "true": "Dead knot", "pred": "Live Knot", "why": "VGG 最大数量错对 (62)"},
    {"model": "vgg11_bn", "true": "Knot missing", "pred": "Dead knot", "why": "VGG 归一化最差 (recall 17.6%)"},
    {"model": "resnet18", "true": "Live Knot", "pred": "Knot with crack", "why": "R18 最大数量错对 (111)"},
]


def pick_sample(df: pd.DataFrame, true_cls: str, pred_cls: str) -> pd.Series:
    """从错对里挑一张真实类概率最低（最迷惑）的样本。"""
    sub = df[(df["true_class"] == true_cls) & (df["pred_class"] == pred_cls)].copy()
    if sub.empty:
        raise ValueError(f"no rows for {true_cls} -> {pred_cls}")
    # 真实类的 softmax 概率最低 = 模型最"自信地错"
    sub["true_prob"] = sub.apply(lambda r: r[f"p_{int(r['true_id'])}"], axis=1)
    return sub.nsmallest(1, "true_prob").iloc[0]


def main() -> None:
    setup()
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.2))

    for col, case in enumerate(CASES):
        model = case["model"]
        color = VGG if model == "vgg11_bn" else RESNET
        csv_path = HANDOFF / "final_test" / f"{model}_predictions.csv"
        df = pd.read_csv(csv_path)
        sample = pick_sample(df, case["true"], case["pred"])

        # 原图
        img_path = DATA / sample["crop_path"]
        img = Image.open(img_path).convert("RGB")

        # 上排：原图
        axes[0, col].imshow(img)
        axes[0, col].axis("off")
        axes[0, col].set_title(f"{case['why']}", fontsize=8.5, color=color, pad=6)

        # 下排：同样的图 + 文字叠加
        axes[1, col].imshow(img)
        axes[1, col].axis("off")
        true_prob = sample[f"p_{int(sample['true_id'])}"]
        pred_prob = sample[f"p_{int(sample['pred_id'])}"]
        overlay = (
            f"真实: {case['true']}\n"
            f"预测: {case['pred']}\n"
            f"P(真实)={true_prob:.3f}  P(预测)={pred_prob:.3f}"
        )
        axes[1, col].text(
            0.02, 0.98, overlay,
            transform=axes[1, col].transAxes,
            va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85),
        )

        rows.append({
            "model": model, "true_class": case["true"], "pred_class": case["pred"],
            "crop_path": sample["crop_path"], "true_prob": round(float(true_prob), 4),
            "pred_prob": round(float(pred_prob), 4), "case": case["why"],
        })

    panel_label(axes[0, 0], "a", x=-0.08, y=1.05)
    panel_label(axes[1, 0], "b", x=-0.08, y=1.05)
    fig.text(0.5, 0.99, "上排：原始裁剪图  |  下排：真实/预测标签与 softmax 置信度叠加",
             ha="center", fontsize=9, color="#4B5058")
    fig.tight_layout()
    save_fig(fig, "fig13_error_cases")
    save_table(pd.DataFrame(rows), "t13_error_cases")


if __name__ == "__main__":
    main()
