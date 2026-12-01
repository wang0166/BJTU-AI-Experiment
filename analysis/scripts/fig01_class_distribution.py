"""FIG-01 八类缺陷总体分布与三集合分布（任务 3.6）。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import ACCENT, DATA, FIGDIR, BASE, VGG, LIGHT, panel_label, save_fig, save_table, setup

MINORITY_THRESHOLD = 300


def main() -> None:
    setup()
    stats = pd.read_csv(DATA / "class_statistics.csv")
    groups = pd.read_csv(DATA / "group_statistics.csv")
    stats = stats.sort_values("total", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    colors = [ACCENT if t < MINORITY_THRESHOLD else VGG for t in stats["total"]]
    ax.barh(stats["class_name"], stats["total"], color=colors, height=0.62)
    for y, (total, pct) in enumerate(zip(stats["total"], stats["total_pct"])):
        ax.text(total + 40, y, f"{total}（{pct:.1f}%）", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 4900)
    ax.set_xlabel("裁剪样本数（全量 9134）")
    ax.set_title("八类缺陷总体分布")
    ax.grid(axis="y", visible=False)
    panel_label(ax, "a", x=-0.42)

    ax = axes[1]
    width = 0.26
    x = range(len(stats))
    splits = [("train", VGG, "训练集（57 组 / 6319）"), ("valid", LIGHT, "验证集（12 组 / 1445）"),
              ("test", BASE, "测试集（12 组 / 1370）")]
    for offset, (key, color, label) in zip((-width, 0.0, width), splits):
        ax.bar([i + offset for i in x], stats[f"{key}_pct"], width=width, color=color, label=label)
    ax.set_xticks(list(x))
    ax.set_xticklabels(stats["class_name"], rotation=42, ha="right", fontsize=7.6)
    ax.set_ylabel("占该集合的比例（%）")
    ax.set_title("三个集合内部的类别占比")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "b", x=-0.10)

    fig.tight_layout(w_pad=1.6)
    fig.text(0.01, -0.06, f"注：绿色 = 少数类（训练集样本数 <{MINORITY_THRESHOLD}）；"
                          f"多数类 Live Knot 44.3%、最少类 Knot missing 1.3%，全量约 34:1。"
                          f"三集合均由来源组划分得到（57/12/12 组）。", fontsize=7, color="#6B7280")
    save_fig(fig, "fig01_class_distribution")

    out = stats.copy()
    out["is_minority"] = out["train_count"] < MINORITY_THRESHOLD
    save_table(out, "t01_class_distribution")
    print(f"  组数统计: " + ", ".join(f"{r.split}={r.source_groups}组/{r.crops}张" for r in groups.itertuples()))


if __name__ == "__main__":
    main()
