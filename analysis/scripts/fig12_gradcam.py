"""FIG-12 Grad-CAM 对比（任务 7.5）。

挑 FIG-13 第一张样本（VGG 误判为 Live Knot 的 Dead knot），对比 VGG11-BN 与 ResNet18 在同一张图上的关注区域。
不修改 D 的任何代码，只 import 其构建函数。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

# 复用 D 的加载链路
D_ROOT = Path(r"c:\Users\25003\Desktop\BJTU-AI-Experiment-main\member-D-to-E_20261201")
sys.path.insert(0, str(D_ROOT / "member-d-finalization"))
sys.path.insert(0, str(D_ROOT / "member-d-strategy-training"))
sys.path.insert(0, str(D_ROOT / "member-d-training"))

from finish_evaluation import read  # noqa: E402
from run_vgg_repeats import build_vgg_gap, MEAN, STD  # noqa: E402
from train_member_d import build_resnet18, sha  # noqa: E402

from common import DATA, FIGDIR, HANDOFF, panel_label, save_fig, setup  # noqa: E402

# 目标样本：FIG-13 第一张（VGG 把 Dead knot 误判为 Live Knot）
SAMPLE_PATH = "test/101700000_0000_c1.jpg"
TRUE_ID = 1  # Dead knot
PRED_ID = 4  # Live Knot

EXPECTED = {
    "vgg11_bn": (41, "9b8fa15fd3d79656a71b81584685567e49d7c41a46ddf317a1121d2853c01d5d"),
    "resnet18": (16, "6ae6602ff238d4690b937971b3f514afa413ea8b6df7de1061cdb823af16fa7d"),
}


def load_model(name: str):
    """复用 verify_for_e.py 的加载逻辑，但只加载需要的模型。"""
    frozen = json.loads((D_ROOT / "member-d-finalization" / "final_test" / "final_selection.json").read_text(encoding="utf-8"))
    selected = next(item for item in frozen["models"] if item["name"] == name)
    epoch, expected_sha = EXPECTED[name]
    ckpt_path = D_ROOT / "member-d-finalization" / selected["checkpoint"]
    metadata = json.loads(ckpt_path.with_name("result.json").read_text(encoding="utf-8"))
    assert sha(ckpt_path) == metadata["best_checkpoint_sha256"] == selected["checkpoint_sha256"] == expected_sha
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert state["epoch"] == metadata["best_epoch"] == selected["validation_best_epoch"] == epoch

    if name == "vgg11_bn":
        from torch import nn
        model = build_vgg_gap()
        tap = next(layer for layer in reversed(list(model.features)) if isinstance(layer, nn.Conv2d))
    else:
        config = selected["config"]["model"]
        model = build_resnet18(config, config["num_classes"])
        tap = model.layer4[-1].conv2
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), tap


def grad_cam(model, tap, img_tensor, target_class):
    """标准 Grad-CAM：注册 hook，前向取梯度，生成热力图。"""
    activations = []
    gradients = []

    def fwd_hook(_m, _i, output):
        activations.append(output)

    def bwd_hook(_m, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = tap.register_forward_hook(fwd_hook)
    h2 = tap.register_full_backward_hook(bwd_hook)
    try:
        with torch.enable_grad():
            logits = model(img_tensor)
            model.zero_grad()
            logits[0, target_class].backward()
    finally:
        h1.remove()
        h2.remove()

    # 权重 = 梯度全局平均
    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(dim=1).squeeze().detach().numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    return cam


def main():
    setup()
    device = torch.device("cpu")
    preproc = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    # 读图（原图 + 预处理后的 tensor）
    img = Image.open(DATA / SAMPLE_PATH).convert("RGB")
    img_tensor = preproc(img).unsqueeze(0).to(device)
    img_np = np.array(img)

    # 两个模型分别画 Grad-CAM
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.0))
    results = []

    for row, (name, title) in enumerate([("vgg11_bn", "VGG11-BN"), ("resnet18", "ResNet18 (SiLU)")]):
        model, tap = load_model(name)
        cam = grad_cam(model, tap, img_tensor, PRED_ID)
        cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0

        # 列 1：原图
        axes[row, 0].imshow(img_np)
        axes[row, 0].axis("off")
        if row == 0:
            axes[row, 0].set_title("原始裁剪图", fontsize=9)

        # 列 2：热力图
        axes[row, 1].imshow(img_np)
        axes[row, 1].imshow(cam_resized, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[row, 1].axis("off")
        if row == 0:
            axes[row, 1].set_title("Grad-CAM 热力图（预测类焦点）", fontsize=9)

        # 列 3：只用高激活区（cam > 0.5）叠加
        mask = cam_resized > 0.5
        overlay = img_np.copy()
        overlay[mask] = (0.5 * img_np[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        axes[row, 2].imshow(overlay)
        axes[row, 2].axis("off")
        if row == 0:
            axes[row, 2].set_title("高激活区（>0.5）高亮", fontsize=9)

        # 行标签
        axes[row, 0].text(-0.15, 0.5, title, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", fontsize=10, fontweight="bold")

        results.append({"model": name, "cam_mean": round(float(cam.mean()), 4),
                        "cam_max": round(float(cam.max()), 4)})

    panel_label(axes[0, 0], "a", x=-0.05, y=1.05)
    panel_label(axes[1, 0], "b", x=-0.05, y=1.05)
    fig.suptitle(f"同一张图（真实=Dead knot, 模型误判为 Live Knot）的 Grad-CAM 对比",
                 fontsize=10, y=0.99)
    fig.tight_layout()
    save_fig(fig, "fig12_gradcam")
    pd.DataFrame(results).to_csv(FIGDIR.parent / "tables" / "t12_gradcam.csv", index=False, encoding="utf-8-sig")
    print(f"  table  -> tables/t12_gradcam.csv")


if __name__ == "__main__":
    main()
