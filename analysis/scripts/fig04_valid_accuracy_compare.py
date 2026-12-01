"""FIG-04 两模型验证准确率曲线对照（任务 7.1）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from common import HANDOFF, RESNET, VGG, save_fig, save_table, setup

VGG_RUN = HANDOFF / "vgg_seed_repeats" / "20261128"
R18_RUN = HANDOFF / "recreated_resnet" / "r18_silu_seed_20261122_recreated"


def summary(run_dir, model_name: str) -> dict:
    history = pd.read_csv(run_dir / "history.csv")
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    best = int(result["best_epoch"])
    row = history[history["epoch"] == best].iloc[0]
    return {"model": model_name, "seed": result["config"]["seed"], "epochs": len(history), "best_epoch": best,
            "best_valid_accuracy": row["valid_accuracy"], "best_valid_macro_f1": row["valid_macro_f1"],
            "last_epoch": int(history["epoch"].max())}


def main() -> None:
    setup()
    vgg = pd.read_csv(VGG_RUN / "history.csv")
    r18 = pd.read_csv(R18_RUN / "history.csv")
    v, r = summary(VGG_RUN, "VGG11-BN"), summary(R18_RUN, "ResNet18")

    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(vgg["epoch"], vgg["valid_accuracy"], color=VGG, lw=1.8,
            label=f"VGG11-BN · t05（seed {v['seed']}）")
    ax.plot(r18["epoch"], r18["valid_accuracy"], color=RESNET, lw=1.8,
            label=f"ResNet18 · SiLU（seed {r['seed']}，本机复建）")

    for run, color, item in ((vgg, VGG, v), (r18, RESNET, r)):
        ax.scatter([item["best_epoch"]], [item["best_valid_accuracy"]], s=26, color=color, zorder=5,
                   edgecolor="white", linewidth=0.8)
        if item["model"] == "ResNet18":
            # 左下角留白处用同色文字标注，靠颜色与图例对应，避免引线穿过曲线
            ax.text(0.02, 0.04, f"ResNet18 最佳 {item['best_valid_accuracy']:.1%}（epoch {item['best_epoch']}）",
                    transform=ax.transAxes, fontsize=7.5, color=color, va="bottom")
        else:
            ax.annotate(f"最佳 {item['best_valid_accuracy']:.1%}（epoch {item['best_epoch']}）",
                        xy=(item["best_epoch"], item["best_valid_accuracy"]),
                        xytext=(-8, 10), textcoords="offset points", fontsize=7.5, color=color,
                        va="bottom", ha="right")
        ax.axvline(item["last_epoch"], color=color, lw=0.8, ls=":", alpha=0.7)

    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集准确率")
    ax.set_xlim(1, max(v["last_epoch"], r["last_epoch"]) + 1)
    ax.set_ylim(0.15, 0.95)
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.02, 0.96, "虚线 = 早停位置；VGG 最佳 epoch 41、ResNet18 最佳 epoch 16",
            transform=ax.transAxes, fontsize=7.5, color="#4B5058", va="top")
    fig.tight_layout()
    save_fig(fig, "fig04_valid_accuracy_compare")
    save_table(pd.DataFrame([v, r]), "t04_valid_accuracy_compare")


if __name__ == "__main__":
    main()
