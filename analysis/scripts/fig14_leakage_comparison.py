"""FIG-14 原始随机划分与来源组划分的泄漏对比（任务 7.6，与成员 A 联合）。"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import ACCENT, BASE, DATA, VGG, panel_label, save_fig, save_table, setup


def split_set(value: str) -> set[str]:
    return {part for part in str(value).split("+") if part}


def main() -> None:
    setup()
    audit = pd.read_csv(DATA / "source_group_audit.csv")
    split = pd.read_csv(DATA / "group_split.csv")

    audit["splits"] = audit["roboflow_splits"].map(split_set)
    audit["n_splits"] = audit["splits"].map(len)
    cross_tv = audit["splits"].map(lambda s: {"train", "valid"} <= s).sum()
    cross_all = audit["splits"].map(lambda s: {"train", "valid", "test"} <= s).sum()
    total_groups = len(audit)

    counts = audit["n_splits"].value_counts().reindex([1, 2, 3]).fillna(0).astype(int)
    new_counts = split["split"].value_counts().reindex(["train", "valid", "test"]).fillna(0).astype(int)
    new_cross = len(split) - split["source_group"].nunique()

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    bars = ax.bar(["只出现在\n1 个集合", "跨越\n2 个集合", "横跨\n3 个集合"],
                  [counts[1], counts[2], counts[3]], color=[ACCENT, BASE, "#D55E00"], width=0.55)
    for bar, value in zip(bars, [counts[1], counts[2], counts[3]]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, str(value), ha="center", fontsize=8.5)
    ax.set_ylabel("来源组数（共 81 组）")
    ax.set_title("原始 Roboflow 划分：组级重叠")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "a", x=-0.16)
    ax.text(0.03, 0.92, f"跨 train+valid：{cross_tv}/{total_groups}\n横跨三集合：{cross_all}/{total_groups}",
            transform=ax.transAxes, fontsize=7.5, color="#4B5058", va="top")

    ax = axes[1]
    bars = ax.bar(["训练集", "验证集", "测试集"], [new_counts["train"], new_counts["valid"], new_counts["test"]],
                  color=[VGG, "#56B4E9", BASE], width=0.5)
    for bar, value in zip(bars, [new_counts["train"], new_counts["valid"], new_counts["test"]]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value} 组", ha="center", fontsize=8.5)
    ax.set_ylabel("来源组数")
    ax.set_title("来源组划分：组级互斥")
    ax.set_ylim(0, new_counts.max() * 1.25)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "b", x=-0.14)
    ax.text(0.03, 0.92, f"同时出现在两个集合的组：{new_cross}", transform=ax.transAxes,
            fontsize=7.5, color=ACCENT, va="top")

    fig.text(0.01, -0.05,
             f"注：原始划分下任意来源组的连续帧会同时出现在训练与测试中，准确率不具泛化意义；"
             f"按文件名前四位重划后 {total_groups} 组全部互斥（seed 20261117，57/12/12）。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig14_leakage_comparison")

    save_table(pd.DataFrame([
        {"scheme": "roboflow_original", "groups": total_groups, "cross_train_valid": int(cross_tv),
         "cross_all_three": int(cross_all), "cross_split_groups": int(total_groups - counts[1])},
        {"scheme": "dataset-v1_grouped", "groups": int(split["source_group"].nunique()),
         "cross_train_valid": int(new_cross), "cross_all_three": int(new_cross), "cross_split_groups": int(new_cross)},
    ]), "t14_leakage")


if __name__ == "__main__":
    main()
