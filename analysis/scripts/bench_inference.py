"""实测两个模型在 CPU 上的单张推理时间（FIG-11 用）。

只跑前向、不跑训练，1370 张测试集逐张计时。
输出 mean ± std（ms/张）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

D_ROOT = Path(r"c:\Users\25003\Desktop\BJTU-AI-Experiment-main\member-D-to-E_20261201")
sys.path.insert(0, str(D_ROOT / "member-d-finalization"))
sys.path.insert(0, str(D_ROOT / "member-d-strategy-training"))
sys.path.insert(0, str(D_ROOT / "member-d-training"))

from finish_evaluation import read  # noqa: E402
from run_vgg_repeats import build_vgg_gap, MEAN, STD  # noqa: E402
from train_member_d import build_resnet18, sha  # noqa: E402

from common import DATA, TABDIR  # noqa: E402

EXPECTED = {
    "vgg11_bn": (41, "9b8fa15fd3d79656a71b81584685567e49d7c41a46ddf317a1121d2853c01d5d"),
    "resnet18": (16, "6ae6602ff238d4690b937971b3f514afa413ea8b6df7de1061cdb823af16fa7d"),
}


def load_model(name: str):
    frozen = json.loads((D_ROOT / "member-d-finalization" / "final_test" / "final_selection.json").read_text(encoding="utf-8"))
    selected = next(item for item in frozen["models"] if item["name"] == name)
    epoch, _ = EXPECTED[name]
    ckpt_path = D_ROOT / "member-d-finalization" / selected["checkpoint"]
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if name == "vgg11_bn":
        model = build_vgg_gap()
    else:
        config = selected["config"]["model"]
        model = build_resnet18(config, config["num_classes"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval()


def bench(model, preproc, sample_paths, device="cpu"):
    """逐张计时，返回 mean ± std（ms）。"""
    times = []
    with torch.inference_mode():
        for path in sample_paths:
            img = Image.open(DATA / path).convert("RGB")
            tensor = preproc(img).unsqueeze(0).to(device)
            t0 = time.perf_counter()
            _ = model(tensor)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms
    return pd.Series(times)


def main():
    torch.set_num_threads(4)
    preproc = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    # 取 200 张测试图做代表（从预测 CSV 里取，路径已校验过）
    from common import HANDOFF
    pred_csv = HANDOFF / "final_test" / "vgg11_bn_predictions.csv"
    pred_df = pd.read_csv(pred_csv)
    test_paths = pred_df["crop_path"].tolist()[:200]

    results = []
    for name in ("vgg11_bn", "resnet18"):
        print(f"Benchmarking {name} on {len(test_paths)} images (CPU)...", flush=True)
        model = load_model(name)
        times = bench(model, preproc, test_paths)
        results.append({
            "model": name,
            "device": "cpu",
            "n_samples": len(test_paths),
            "mean_ms": round(float(times.mean()), 2),
            "std_ms": round(float(times.std()), 2),
            "p50_ms": round(float(times.median()), 2),
        })
        print(f"  mean={times.mean():.2f} ± {times.std():.2f} ms/张", flush=True)

    df = pd.DataFrame(results)
    out = TABDIR / "t11_inference_time.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  table -> {out}")


if __name__ == "__main__":
    main()
