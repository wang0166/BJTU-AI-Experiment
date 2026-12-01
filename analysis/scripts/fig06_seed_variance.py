"""FIG-06 最佳配置多种子均值±标准差（任务 7.2）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ACCENT, C_RUNS, HANDOFF, RESNET, VGG, panel_label, save_fig, save_table, setup


def main() -> None:
    setup()
    c_seed = json.loads((C_RUNS / "seed_summary.json").read_text(encoding="utf-8"))
    vgg_sel = json.loads((HANDOFF / "final_test" / "final_selection.json").read_text(encoding="utf-8"))

    # VGG 三种子（D 重跑，20261128/29/30）
    vgg_runs = []
    for day in ("20261128", "20261129", "20261130"):
        r = json.loads((HANDOFF / "vgg_seed_repeats" / day / "result.json").read_text(encoding="utf-8"))
        vgg_runs.append({"seed": day, "acc": r["validation_accuracy"], "mf1": r["validation_macro_f1"]})
    vgg_df = pd.DataFrame(vgg_runs)

    # ResNet 三种子（C 复验，20261123/24/25）
    r18_runs = []
    for run in c_seed["runs"]:
        r18_runs.append({"seed": str(run["seed"]), "acc": run["validation_accuracy"], "mf1": run["validation_macro_f1"]})
    r18_df = pd.DataFrame(r18_runs)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, df, color, title, letter, offset, source in (
        (axes[0], vgg_df, VGG, "VGG11-BN（D 重跑，3 种子）", "a", -0.20, "20261128/29/30"),
        (axes[1], r18_df, RESNET, "ResNet18（C 复验，3 种子）", "b", -0.06, "20261123/24/25"),
    ):
        mean, std = df["mf1"].mean(), df["mf1"].std(ddof=1)
        ax.bar([0], [mean], color=color, width=0.4, yerr=std, capsize=6, error_kw={"lw": 1.2})
        for i, row in enumerate(df.itertuples()):
            ax.scatter([0.12 + i * 0.12], [row.mf1], s=30, color=color, zorder=5, edgecolor="white", linewidth=0.8)
        ax.text(0, mean + std + 0.012, f"{mean:.4f} ± {std:.4f}", ha="center", fontsize=8.5, color=color)
        ax.set_xticks([0])
        ax.set_xticklabels([f"均值±\n样本标准差"], fontsize=7.8)
        ax.set_ylim(0.55, 0.85)
        ax.set_ylabel("验证集 Macro-F1")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        panel_label(ax, letter, x=offset)
        ax.text(0.5, 0.04, f"种子：{source}", transform=ax.transAxes, ha="center", fontsize=7, color="#6B7280")

    fig.text(0.01, -0.06,
             "注：两个模型的三种子来自不同来源，不能合并成单一「两模型均值」。"
             "VGG 最终种子 20261128 的单点 0.7636 高于其均值 0.6855，属于上沿样本，报告需同时给出均值与单点。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig06_seed_variance")

    table = pd.DataFrame([
        {"model": "VGG11-BN", "source": "D_repeats", "seeds": "20261128,20261129,20261130",
         "mean_macro_f1": round(vgg_df["mf1"].mean(), 4), "sample_std": round(vgg_df["mf1"].std(ddof=1), 4),
         "mean_accuracy": round(vgg_df["acc"].mean(), 4)},
        {"model": "ResNet18", "source": "C_repeats", "seeds": "20261123,20261124,20261125",
         "mean_macro_f1": round(r18_df["mf1"].mean(), 4), "sample_std": round(r18_df["mf1"].std(ddof=1), 4),
         "mean_accuracy": round(r18_df["acc"].mean(), 4)},
    ])
    save_table(table, "t06_seed_variance")


if __name__ == "__main__":
    main()
