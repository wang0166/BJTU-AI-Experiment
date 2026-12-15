"""Check the final Markdown report against the published PaddlePaddle records."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/report/report.md"
FIGURES = ROOT / "experiments_paddle/figures"
ANALYSIS = ROOT / "experiments_paddle/analysis_tables"

FIGURES_BY_FILE = {
    "fig01_class_distribution.png": "1",
    "fig02_vgg_curves.png": "2",
    "fig03_resnet_curves.png": "3",
    "fig04_validation_comparison.png": "4",
    "fig05_final_test_comparison.png": "5",
    "fig06_seed_variance.png": "6",
    "fig07_resnet_sensitivity.png": "7",
    "fig08_vgg_sensitivity.png": "8",
    "fig09_confusion_matrix.png": "9",
    "fig10_per_class_metrics.png": "10",
    "fig11_efficiency.png": "11",
    "fig12_gradcam.png": "12",
    "fig13_error_cases.png": "13",
    "fig14_source_group_overlap.png": "14",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    text = REPORT.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Figure files, embeds, labels and captions use the same source numbering.
    embedded = re.findall(r"!\[图 (\d+) [^\]]*\]\(\.\./\.\./experiments_paddle/figures/(fig\d\d_[a-z0-9_]+\.png)\)", text)
    require(len(embedded) == 14, f"Expected 14 figure embeds, found {len(embedded)}")
    embedded_names = [name for _, name in embedded]
    require(set(embedded_names) == set(FIGURES_BY_FILE), "Figure files are missing or duplicated")
    for number, name in embedded:
        require(FIGURES_BY_FILE[name] == number, f"Figure label/file mismatch: {number} -> {name}")
        require((FIGURES / name).is_file(), f"Missing figure file: {name}")
        require(f"**图 {number}**" in text, f"Missing caption for 图 {number}")
    require(len(set(embedded_names)) == 14, "Duplicate figure embed")

    # Every figure image is immediately followed by its caption.
    for index, line in enumerate(lines):
        match = re.match(r"!\[图 (\d+) ", line.strip())
        if not match:
            continue
        next_index = index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        require(next_index < len(lines) and lines[next_index].strip().startswith(f"**图 {match.group(1)}**"),
                f"Figure {match.group(1)} has no adjacent caption")

    # Numbered table captions are ordered and precede their tables.
    table_captions = [(i, int(m.group(1))) for i, line in enumerate(lines)
                      if (m := re.match(r"^\*\*表 (\d+)\*\*", line.strip()))]
    require([number for _, number in table_captions] == list(range(1, 11)),
            "Numbered table captions must be 1..10 in order")
    for index, number in table_captions:
        next_index = index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        require(next_index < len(lines) and lines[next_index].lstrip().startswith("|"),
                f"表 {number} is not followed by its table")

    # Local links resolve; no process placeholders remain.
    for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "#")):
            continue
        require((REPORT.parent / target.split("#")[0]).resolve().exists(), f"Broken local link: {target}")
    for pattern in ("待补", "待填", "TODO", "C:\\\\"):
        require(pattern not in text, f"Placeholder remains: {pattern}")
    for stale in ("72.85%", "0.6040", "0.7148", "提交层面的局限", "VGG 头宽度", "加粗为该模型选型最高项"):
        require(stale not in text, f"Stale/inconsistent text remains: {stale}")

    # Official final test numbers and registry counts.
    final = {
        model: json.loads((ROOT / f"experiments_paddle/final_test/{model}/test_result.json").read_text("utf-8"))
        for model in ("resnet18", "vgg11_bn")
    }
    for model, result in final.items():
        require(f"{result['accuracy']:.2%}" in text, f"Missing final accuracy for {model}")
        require(f"{result['macro_f1']:.4f}" in text, f"Missing final macro-F1 for {model}")
    registry = list(csv.DictReader((ROOT / "experiments_paddle/experiment_registry.csv").open(encoding="utf-8-sig")))
    require(len(registry) == 17, "Unexpected completed registry count")
    require(sum(int(row["counts_toward_15"]) for row in registry) == 15, "Unexpected tuning count")
    for row in registry:
        require(f"{float(row['validation_accuracy']):.2%}" in text,
                f"Missing registry accuracy for {row['experiment_id']}")
        require(f"{float(row['validation_macro_f1']):.4f}" in text,
                f"Missing registry macro-F1 for {row['experiment_id']}")

    # Supplementary bootstrap analysis.
    uncertainty = json.loads((ANALYSIS / "report_uncertainty.json").read_text("utf-8"))
    image = uncertainty["image_bootstrap"]
    group = uncertainty["source_group_cluster_bootstrap"]
    for scheme, label in ((image, "image"), (group, "group")):
        for model in ("resnet18", "vgg11_bn"):
            accuracy = scheme["models"][model]["accuracy"]
            macro_f1 = scheme["models"][model]["macro_f1"]
            require(f"{accuracy['ci95'][0]:.2%}–{accuracy['ci95'][1]:.2%}" in text,
                    f"Missing {label} accuracy CI for {model}")
            require(f"{macro_f1['ci95'][0]:.4f}–{macro_f1['ci95'][1]:.4f}" in text,
                    f"Missing {label} macro-F1 CI for {model}")
        for metric, digits in (("accuracy", 2), ("macro_f1", 4)):
            difference = scheme["differences_resnet18_minus_vgg11_bn"][metric]
            if metric == "accuracy":
                lower = difference["ci95"][0] * 100
                upper = difference["ci95"][1] * 100
                rendered = f"{lower:+.2f} 至 {upper:+.2f} 个百分点".replace("-", "−")
            else:
                rendered = f"{difference['ci95'][0]:+.4f} 至 {difference['ci95'][1]:+.4f}".replace("-", "−")
            require(rendered in text, f"Missing {label} {metric} difference CI: {rendered}")
    require("1,032" in text and "147" in text and "p=0.772" in text,
            "Missing McNemar result")

    # Dataset counts in the supporting data documents.
    expected_counts = "Knot with crack 524 / Live Knot 4047 / Marrow 206 / Quartzity 165 / Resin 648"
    for doc in ("docs/data_pipeline.md", "docs/dataset_handoff.md"):
        body = (ROOT / doc).read_text(encoding="utf-8")
        require(expected_counts in body, f"Final class counts absent from {doc}")
        require("覆盖 60 个来源组" not in body, f"Stale spot-check group count in {doc}")
    handoff = (ROOT / "docs/dataset_handoff.md").read_text(encoding="utf-8")
    require("覆盖 69 个来源组" in handoff, "Final spot-check group count absent from dataset_handoff.md")

    print("PASS: 14 figures, 10 ordered table captions, local links and no placeholders")
    print("PASS: final test values, 17 registry records, 15 tuning experiments, uncertainty table")
    print("PASS: data-document class counts and 160-sample group count")


if __name__ == "__main__":
    main()
