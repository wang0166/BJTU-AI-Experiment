"""FIG-02 VGG11-BN 训练/验证损失与准确率曲线（任务 7.1）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from common import BASE, EXPERIMENTS, HANDOFF, VGG, panel_label, save_fig, save_table, setup

FINAL_RUN = HANDOFF / "vgg_seed_repeats" / "20261128"
BASE_RUN = EXPERIMENTS / "vgg_baseline"


def best_epoch(run_dir) -> int:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    return int(result["best_epoch"])


def main() -> None:
    setup()
    final = pd.read_csv(FINAL_RUN / "history.csv")
    baseline = pd.read_csv(BASE_RUN / "history.csv")
    final_best, base_best = best_epoch(FINAL_RUN), best_epoch(BASE_RUN)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9))

    for ax, metric, ylabel, letter in (
        (axes[0], "loss", "交叉熵损失", "a"),
        (axes[1], "accuracy", "准确率", "b"),
    ):
        ax.plot(final["epoch"], final[f"train_{metric}"], color=VGG, lw=1.0, ls="--", alpha=0.75,
                label="t05 最终配置 · 训练")
        ax.plot(final["epoch"], final[f"valid_{metric}"], color=VGG, lw=1.8,
                label="t05 最终配置 · 验证")
        ax.plot(baseline["epoch"], baseline[f"train_{metric}"], color=BASE, lw=1.0, ls="--", alpha=0.75,
                label="baseline · 训练")
        ax.plot(baseline["epoch"], baseline[f"valid_{metric}"], color=BASE, lw=1.6,
                label="baseline · 验证")

        ax.axvline(final_best, color=VGG, lw=0.9, ls=":", alpha=0.9)
        ax.axvline(base_best, color=BASE, lw=0.9, ls=":", alpha=0.9)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, max(final["epoch"].max(), baseline["epoch"].max()) + 1)
        panel_label(ax, letter, x=-0.13)

    axes[0].set_title("损失曲线")
    axes[1].set_title("准确率曲线")
    axes[0].legend(frameon=False, loc="upper right", fontsize=7.5)

    final_loss = float(final.loc[final["epoch"] == final_best, "valid_loss"].iloc[0])
    final_acc = float(final.loc[final["epoch"] == final_best, "valid_accuracy"].iloc[0])
    axes[0].scatter([final_best], [final_loss], s=24, color=VGG, zorder=5, edgecolor="white", linewidth=0.8)
    axes[1].scatter([final_best], [final_acc], s=24, color=VGG, zorder=5, edgecolor="white", linewidth=0.8)
    axes[1].text(0.02, 0.97, f"t05 最佳 epoch {final_best}：验证准确率 {final_acc:.1%}\n"
                             f"第 {int(final['epoch'].max())} 轮早停",
                 transform=axes[1].transAxes, fontsize=7.5, color=VGG, va="top")

    fig.text(0.01, -0.05, f"注：点线 = 最佳 epoch（t05 第 {final_best} 轮、baseline 第 {base_best} 轮）；"
                          f"t05 第 {int(final['epoch'].max())} 轮早停，baseline 跑满 "
                          f"{int(baseline['epoch'].max())} 轮。t05 用 seed 20261128，baseline 用 seed 20261127，"
                          f"两组仅作曲线形状对照。",
             fontsize=7, color="#6B7280")

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig02_vgg_curves")

    rows = []
    for name, path, best, seed in (
        ("vgg_t05_unweighted_ce_seed_20261128", FINAL_RUN / "history.csv", final_best, 20261128),
        ("vgg_baseline", BASE_RUN / "history.csv", base_best, 20261127),
    ):
        history = pd.read_csv(path)
        last = history[history["epoch"] == best].iloc[0]
        rows.append({"run": name, "seed": seed, "epochs": len(history), "best_epoch": best,
                     "valid_loss": round(float(last["valid_loss"]), 4),
                     "valid_accuracy": round(float(last["valid_accuracy"]), 4),
                     "valid_macro_f1": round(float(last["valid_macro_f1"]), 4)})
    save_table(pd.DataFrame(rows), "t02_vgg_curve_summary")


if __name__ == "__main__":
    main()
