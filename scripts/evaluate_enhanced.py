"""Score the deployed ONNX predictor on the frozen validation or test crops."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wood_defect.paddle_pipeline.metrics import summarize

DATA = ROOT / "processed/dataset-v1"
OLD = ROOT / "experiments_paddle"
ZH = ("裂纹", "死节", "缺节", "带裂纹的节", "活节", "髓心", "Quartzity", "树脂")
PAIRS = ((1, 4), (4, 1), (7, 4), (4, 7), (7, 1), (1, 7), (3, 4), (4, 3))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_data(split):
    freeze = json.loads((OLD / "final_freeze.json").read_text("utf-8"))
    files = ("manifest.csv", "group_split.csv", "class_mapping.json")
    hashes = {name: digest(DATA / name) for name in files}
    if not freeze["models"] or any(m["dataset_sha256"] != hashes for m in freeze["models"]):
        raise ValueError("Dataset differs from final_freeze.json")
    classes = json.loads((DATA / "class_mapping.json").read_text("utf-8"))["classes"]
    names = [c["name"] for c in sorted(classes, key=lambda c: c["id"])]
    rows = [r for r in read_csv(DATA / "manifest.csv") if r["split"] == split]
    return rows, names, hashes


def baseline(split, rows, names):
    if split == "valid":
        return json.loads((OLD / "d_r18_unweighted_ce/best_validation.json").read_text("utf-8"))
    old = read_csv(OLD / "final_test/resnet18/predictions.csv")
    by_path = {r["crop_path"]: r for r in old}
    if len(old) != len(rows) or set(by_path) != {r["crop_path"] for r in rows}:
        raise ValueError("ResNet18 predictions do not cover the same test crops")
    aligned = [by_path[r["crop_path"]] for r in rows]
    if any(r["class_id"] != o["true_id"] for r, o in zip(rows, aligned)):
        raise ValueError("ResNet18 ground truth differs from the manifest")
    return summarize([r["class_id"] for r in rows], [o["predicted_id"] for o in aligned], names)


def errors(metrics):
    matrix = metrics["confusion_matrix"]
    return {f"{ZH[i]} → {ZH[j]}": matrix[i][j] for i, j in PAIRS}


def comparison(result, old):
    split = "测试集" if result["split"] == "test" else "验证集"
    lines = [
        f"# 木材缺陷八分类{split}对照",
        "",
        f"共 {result['samples']} 张裁剪图。增强版使用网页的 ONNX CPU 推理，按第一名计分。",
        "",
        "| 指标 | 原 ResNet18 | 增强版 |", "|---|---:|---:|",
        f"| 准确率 | {old['accuracy']:.2%} | {result['accuracy']:.2%} |",
        f"| Macro-F1 | {old['macro_f1']:.4f} | {result['macro_f1']:.4f} |",
    ]
    for i, (a, b) in enumerate(zip(old["per_class"], result["per_class"], strict=True)):
        lines.append(f"| {ZH[i]}召回率（{b['support']} 张） | {a['recall']:.2%} | {b['recall']:.2%} |")
    lines += ["", "| 真实类别 → 误判类别 | 原 ResNet18（张） | 增强版（张） |", "|---|---:|---:|"]
    for pair, count in errors(old).items():
        lines.append(f"| {pair} | {count} | {result['directed_errors'][pair]} |")
    n = result["samples"] - result["review"]
    lines.extend(["", "## 网页复核提示", "",
                  f"前两名置信度差距低于 {result['review_margin']:.0%} 时提示复核。"
                  f"共提示 {result['review']} 张，所有样本均已纳入上表。"])
    if n:
        lines.append(f"未提示的 {n} 张占 {n/result['samples']:.2%}，"
                     f"其中 {result['kept_correct']} 张正确，子集准确率 {result['kept_correct']/n:.2%}。")
    return "\n".join(lines) + "\n"


def evaluate(split, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows, names, hashes = load_data(split)
    old = baseline(split, rows, names)
    config = ROOT / "models/enhanced/config.json"
    config_hash = digest(config)
    from wood_defect.enhanced import load_enhanced

    predict = load_enhanced(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    truth, predictions = [], []
    review_count = kept_correct = 0
    with (output / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["crop_path", "source_group", "true_id", "true_class",
                         "predicted_id", "predicted_class", "confidence", "second_class", "margin", "review"])
        for i, row in enumerate(rows, 1):
            with Image.open(DATA / row["crop_path"]) as image:
                top, second, _ = predict(image)
            y, p = int(row["class_id"]), names.index(top["label"])
            margin = top["confidence"] - second["confidence"]
            review = margin < predict.review_margin
            review_count += review
            kept_correct += not review and y == p
            truth.append(y)
            predictions.append(p)
            writer.writerow([row["crop_path"], row["source_group"], y, names[y], p, names[p],
                             top["confidence"], second["label"], margin, int(review)])
            if i % 100 == 0:
                print(f"{split} {i}/{len(rows)}", flush=True)
    result = summarize(truth, predictions, names)
    result.update(split=split, samples=len(rows), correct=sum(y == p for y, p in zip(truth, predictions)),
                  review_margin=predict.review_margin, review=review_count, kept_correct=kept_correct,
                  directed_errors=errors(result), dataset_sha256=hashes, config_sha256=config_hash,
                  device="cpu", framework="onnxruntime", seconds=time.perf_counter() - started)
    report = comparison(result, old)
    (output / f"{split}_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    (output / "comparison.md").write_text(report, "utf-8")
    print(f"{split}: {result['correct']}/{len(rows)} accuracy={result['accuracy']:.4%} "
          f"macro_f1={result['macro_f1']:.4f} output={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--output", type=Path, help="New directory for this evaluation")
    args = parser.parse_args()
    evaluate(args.split, args.output or ROOT / "experiments_enhanced" / args.split)
