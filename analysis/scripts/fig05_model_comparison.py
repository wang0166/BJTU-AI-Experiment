"""FIG-05 模型对比：测试集指标与验证/测试落差（任务 5.4 / 7.2）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from common import HANDOFF, RESNET, VGG, panel_label, save_fig, save_table, setup

FINAL = HANDOFF / "final_test"


def main() -> None:
    setup()
    metrics = {key: json.loads((FINAL / f"{key}_metrics.json").read_text(encoding="utf-8"))
               for key in ("vgg11_bn", "resnet18")}
    selection = json.loads((FINAL / "final_selection.json").read_text(encoding="utf-8"))
    valid = {item["name"]: item for item in selection["models"]}

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))

    # (a) 测试集两项主指标
    ax = axes[0]
    labels = ["准确率", "Macro-F1"]
    x = range(len(labels))
    width = 0.34
    values = {
        "VGG11-BN": [metrics["vgg11_bn"]["accuracy"], metrics["vgg11_bn"]["macro_f1"]],
        "ResNet18": [metrics["resnet18"]["accuracy"], metrics["resnet18"]["macro_f1"]],
    }
    for offset, (name, color, vals) in zip((-width / 2, width / 2),
                                           (("VGG11-BN", VGG, values["VGG11-BN"]),
                                            ("ResNet18", RESNET, values["ResNet18"]))):
        bars = ax.bar([i + offset for i in x], vals, width, color=color, label=name)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2%}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("测试集得分（1370 张 / 12 个来源组）")
    ax.set_title("最终模型测试集表现")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "a", x=-0.13)

    # (b) 同一运行的验证→测试落差（统一画成下降幅度，避免两柱标签挤在一起）
    ax = axes[1]
    vgg_run = json.loads((HANDOFF / "vgg_seed_repeats" / "20261128" / "result.json").read_text(encoding="utf-8"))
    r18_run = json.loads((HANDOFF / "recreated_resnet" / "r18_silu_seed_20261122_recreated" / "result.json")
                         .read_text(encoding="utf-8"))
    groups = ["VGG11-BN\n准确率", "VGG11-BN\nMacro-F1", "ResNet18\n准确率", "ResNet18\nMacro-F1"]
    val_vals = [vgg_run["validation_accuracy"], vgg_run["validation_macro_f1"],
                r18_run["validation_accuracy"], r18_run["validation_macro_f1"]]
    test_vals = [metrics["vgg11_bn"]["accuracy"], metrics["vgg11_bn"]["macro_f1"],
                 metrics["resnet18"]["accuracy"], metrics["resnet18"]["macro_f1"]]
    drops = [(v - t) * 100 for v, t in zip(val_vals, test_vals)]
    bars = ax.bar(range(4), drops, color=[VGG, VGG, RESNET, RESNET], width=0.55)
    for bar, drop, v, t in zip(bars, drops, val_vals, test_vals):
        center = bar.get_x() + bar.get_width() / 2
        ax.text(center, drop + 0.15, f"−{drop:.1f} pt", ha="center", fontsize=8)
        ax.text(center, drop + 0.62, f"{v:.1%}→{t:.1%}", ha="center", fontsize=6.6, color="#6B7280")
    ax.set_xticks(range(4))
    ax.set_xticklabels(groups, rotation=24, ha="right", fontsize=7.6)
    ax.set_ylim(0, max(drops) * 1.55)
    ax.set_ylabel("验证集 − 测试集（百分点）")
    ax.set_title("同一运行的泛化落差")
    ax.grid(axis="x", visible=False)
    panel_label(ax, "b", x=-0.10)

    fig.text(0.01, -0.07,
             f"注：测试集差值为准确率 {(values['VGG11-BN'][0] - values['ResNet18'][0]) * 100:.2f} pt、"
             f"Macro-F1 {(values['VGG11-BN'][1] - values['ResNet18'][1]) * 100:.2f} pt（VGG11-BN − ResNet18）。"
             "ResNet18 最终权重为本机复建；C 公开的 SiLU 三种子验证 Macro-F1 为 "
             f"{selection['resnet_published_seed_macro_f1_mean']:.4f}±{selection['resnet_published_seed_macro_f1_sample_std']:.4f}，"
             "与本图所用单次运行（0.6510）不同源，报告中不可混用。", fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig05_model_comparison")

    registry = pd.read_csv(HANDOFF / "experiment_registry_15.csv").set_index("experiment_id")
    rows = [
        {"source": "final_test", "metric": "accuracy", "vgg11_bn": metrics["vgg11_bn"]["accuracy"],
         "resnet18": metrics["resnet18"]["accuracy"]},
        {"source": "final_test", "metric": "macro_f1", "vgg11_bn": metrics["vgg11_bn"]["macro_f1"],
         "resnet18": metrics["resnet18"]["macro_f1"]},
        {"source": "final_test", "metric": "balanced_accuracy", "vgg11_bn": metrics["vgg11_bn"]["balanced_accuracy"],
         "resnet18": metrics["resnet18"]["balanced_accuracy"]},
        {"source": "validation", "metric": "accuracy", "vgg11_bn": val_vals[0], "resnet18": val_vals[2]},
        {"source": "validation", "metric": "macro_f1", "vgg11_bn": val_vals[1], "resnet18": val_vals[3]},
        {"source": "registry_baseline", "metric": "val_macro_f1",
         "vgg11_bn": registry.loc["vgg11_bn_baseline_local", "validation_macro_f1"],
         "resnet18": registry.loc["resnet18_baseline", "validation_macro_f1"]},
    ]
    save_table(pd.DataFrame(rows), "t05_model_comparison")


if __name__ == "__main__":
    main()
