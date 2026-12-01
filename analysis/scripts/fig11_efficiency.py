"""FIG-11 参数量 / 训练耗时 / 峰值显存 / 推理时间效率对比（任务 7.2）。"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from common import HANDOFF, RESNET, VGG, panel_label, save_fig, save_table, setup


def main() -> None:
    setup()
    registry = pd.read_csv(HANDOFF / "experiment_registry_15.csv").set_index("experiment_id")
    vgg_run = json.loads((HANDOFF / "vgg_seed_repeats" / "20261128" / "result.json").read_text(encoding="utf-8"))
    r18_run = json.loads((HANDOFF / "recreated_resnet" / "r18_silu_seed_20261122_recreated" / "result.json")
                         .read_text(encoding="utf-8"))
    infer = pd.read_csv(__file__.replace("fig11_efficiency.py", "") + "../tables/t11_inference_time.csv").set_index("model")

    data = {
        "params_m": [registry.loc["vgg_t05_unweighted_ce", "parameter_count"] / 1e6,
                     registry.loc["r18_silu", "parameter_count"] / 1e6],
        "train_min": [vgg_run["seconds"] / 60, r18_run["training_seconds"] / 60],
        "peak_mib": [float(registry.loc["vgg_t05_unweighted_ce", "peak_gpu_memory_mib"]),
                     r18_run["peak_gpu_memory_mib"]],
        "infer_ms": [infer.loc["vgg11_bn", "mean_ms"], infer.loc["resnet18", "mean_ms"]],
    }

    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
    specs = [
        ("params_m", "参数量（M）", "参数规模", "a", "{:.2f}"),
        ("train_min", "训练耗时（分钟）", "训练成本", "b", "{:.1f}"),
        ("peak_mib", "峰值显存（MiB）", "显存占用（batch 64 + AMP）", "c", "{:.0f}"),
        ("infer_ms", "推理时间（ms/张）", "CPU 单张前向（200 张代表）", "d", "{:.1f}"),
    ]
    for ax, (key, ylabel, title, letter, fmt) in zip(axes, specs):
        colors = [VGG, RESNET]
        if key == "peak_mib":
            # VGG 最终种子未记录峰值显存，用浅色标记它取自 t05（seed 20261127）台账
            colors = ["#8FB4D6", RESNET]
        bars = ax.bar(["VGG11-BN", "ResNet18"], data[key], color=colors, width=0.55)
        for bar, value in zip(bars, data[key]):
            label = fmt.format(value)
            if key == "peak_mib" and value == data[key][0]:
                label += "*"
            if key == "infer_ms":
                label = f"{label}†"
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.02, label, ha="center", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, max(data[key]) * 1.22)
        ax.grid(axis="x", visible=False)
        panel_label(ax, letter, x=-0.25, y=1.04)

    fig.text(0.01, -0.12,
             "注：训练耗时为最终运行实测（VGG 1777.1 s / ResNet18 800.5 s）；* VGG 最终种子未记录峰值显存，"
             "取同配置 t05（seed 20261127）台账值；† 推理时间为 CPU 实测（200 张测试图代表，mean ± std = "
             f"{infer.loc['vgg11_bn', 'mean_ms']:.1f}±{infer.loc['vgg11_bn', 'std_ms']:.1f} ms vs "
             f"{infer.loc['resnet18', 'mean_ms']:.1f}±{infer.loc['resnet18', 'std_ms']:.1f} ms），"
             "正式部署应为 GPU，此处仅作相对参考。",
             fontsize=7, color="#6B7280")
    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig11_efficiency")
    save_table(pd.DataFrame({"item": list(data), "unit": ["M 参数", "min", "MiB", "ms/张"],
                             "vgg11_bn": [v[0] for v in data.values()],
                             "resnet18": [v[1] for v in data.values()]}), "t11_efficiency")


if __name__ == "__main__":
    main()
