"""Build the course report figures from the frozen Paddle experiment evidence."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_paddle_analysis import final_tables, validation_tables

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("resnet18", "vgg11_bn")
LABEL = {"resnet18": "ResNet18", "vgg11_bn": "VGG11-BN"}
COLORS = {"resnet18": "#0072B2", "vgg11_bn": "#D55E00"}
SPLITS = ("train", "valid", "test")


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, output, name):
    for suffix in ("svg", "png"):
        path = output / f"{name}.{suffix}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        if suffix == "svg":
            rows = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(row.rstrip() for row in rows) + "\n", encoding="utf-8")
    plt.close(fig)


def two_bars(ax, values, title, *, percent=False):
    bars = ax.bar([LABEL[m] for m in FAMILIES], values, color=[COLORS[m] for m in FAMILIES], width=0.55)
    ax.bar_label(bars, labels=[f"{x:.2%}" if percent else f"{x:.3f}" for x in values], padding=3)
    ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.19)


def dataset_figures(rows, names, output):
    group_sets = {s: {row["source_group"] for row in rows if row["split"] == s} for s in SPLITS}
    counts = Counter((row["split"], row["class_name"]) for row in rows)
    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    x = np.arange(len(names))
    for i, split in enumerate(SPLITS):
        ax.bar(x + (i - 1) * 0.25, [counts[split, name] for name in names], width=0.24, label=split)
    ax.set_yscale("log")
    ax.set_xticks(x, names, rotation=22, ha="right")
    ax.set_ylabel("Crops (log scale)")
    ax.set_title("Frozen dataset-v1 class distribution")
    ax.legend()
    save(fig, output, "fig01_class_distribution")

    overlap = np.array([[len(group_sets[a] & group_sets[b]) for b in SPLITS] for a in SPLITS])
    fig, ax = plt.subplots(figsize=(4.4, 3.8), layout="constrained")
    ax.imshow(overlap, cmap="Blues")
    for i, row in enumerate(overlap):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center", color="white" if value > 30 else "black")
    ax.set_xticks(range(3), SPLITS)
    ax.set_yticks(range(3), SPLITS)
    ax.set_title("Shared source groups by split")
    save(fig, output, "fig14_source_group_overlap")


def curve_figures(rows, curves, output):
    by_trial = defaultdict(list)
    for row in curves:
        by_trial[row["experiment_id"]].append(row)
    for family, curve_name, sensitivity_name in (
        ("vgg11_bn", "fig02_vgg_curves", "fig08_vgg_sensitivity"),
        ("resnet18", "fig03_resnet_curves", "fig07_resnet_sensitivity"),
    ):
        selected = [row for row in rows if row["model"] == family]
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), layout="constrained")
        for trial in selected:
            history = by_trial[trial["experiment_id"]]
            epochs = [int(row["epoch"]) for row in history]
            for ax, metric in zip(axes, ("valid_loss", "valid_macro_f1"), strict=True):
                vals = [float(row[metric]) for row in history]
                line, = ax.plot(epochs, vals, linewidth=1.1, label=trial["experiment_id"])
                best = epochs.index(trial["best_epoch"])
                ax.scatter(epochs[best], vals[best], s=12, color=line.get_color())
                ax.set_xlabel("Epoch")
        axes[0].set_title("Validation loss")
        axes[1].set_title("Validation Macro-F1")
        axes[1].legend(fontsize=7, loc="lower right", frameon=False)
        fig.suptitle(f"{LABEL[family]} Paddle validation curves")
        save(fig, output, curve_name)

        fig, ax = plt.subplots(figsize=(8.6, 2.5 + len(selected) * 0.25), layout="constrained")
        ordered = sorted(selected, key=lambda row: row["validation_macro_f1"])
        bars = ax.barh([row["experiment_id"] for row in ordered], [row["validation_macro_f1"] for row in ordered],
                       color=["#888888" if row["factor"] == "baseline" else COLORS[family] for row in ordered])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(xlim=(0, 1), xlabel="Best validation Macro-F1",
               title=f"{LABEL[family]} controlled experiment comparison")
        save(fig, output, sensitivity_name)


def metrics_figures(root, selected, validation, results, output):
    for title, name, values in (
        ("Selected configurations on validation", "fig04_validation_comparison", validation),
        ("Frozen models on the test split", "fig05_final_test_comparison", results),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), layout="constrained")
        two_bars(axes[0], [values[m]["accuracy"] for m in FAMILIES], "Accuracy", percent=True)
        two_bars(axes[1], [values[m]["macro_f1"] for m in FAMILIES], "Macro-F1")
        fig.suptitle(title)
        save(fig, output, name)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    seeds = {fam: read_json(root / "seed_repeats" / fam / "seed_summary.json") for fam in FAMILIES}
    for ax, key, label in zip(axes, ("validation_accuracy", "validation_macro_f1"), ("Accuracy", "Macro-F1"), strict=True):
        for i, fam in enumerate(FAMILIES):
            stats = seeds[fam][key]
            ax.errorbar(i, stats["mean"], yerr=stats["sample_std"], fmt="o", capsize=5, color=COLORS[fam])
            ax.scatter([i - 0.10, i, i + 0.10], [row[key] for row in seeds[fam]["rows"]],
                       color=COLORS[fam], alpha=0.42, marker="x")
        ax.set_xticks(range(2), [LABEL[m] for m in FAMILIES])
        ax.set_title(f"{label} mean ± sample SD")
    fig.suptitle("Three independent validation repeats for each family")
    save(fig, output, "fig06_seed_variance")

    names = [row["class_name"] for row in results[FAMILIES[0]]["per_class"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0), layout="constrained")
    for ax, fam in zip(axes, FAMILIES, strict=True):
        matrix = np.array(results[fam]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, value, ha="center", va="center", fontsize=8,
                        color="white" if value > matrix.max() * 0.58 else "black")
        ax.set_xticks(range(8), names, rotation=45, ha="right")
        ax.set_yticks(range(8), names)
        ax.set(xlabel="Predicted class", ylabel="True class", title=LABEL[fam])
    fig.suptitle("Test set confusion matrices (counts)")
    save(fig, output, "fig09_confusion_matrix")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.2), layout="constrained")
    x = np.arange(8)
    for ax, metric in zip(axes, ("precision", "recall", "f1"), strict=True):
        for i, fam in enumerate(FAMILIES):
            ax.bar(x + (i - 0.5) * 0.35, [row[metric] for row in results[fam]["per_class"]],
                   width=0.34, label=LABEL[fam], color=COLORS[fam])
        ax.set_xticks(x, names, rotation=12, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(metric.capitalize())
    axes[0].legend(loc="lower right")
    save(fig, output, "fig10_per_class_metrics")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), layout="constrained")
    for ax, values, title in zip(axes.flat, (
        [selected[m]["parameter_count"] / 1e6 for m in FAMILIES],
        [selected[m]["training_seconds"] / 60 for m in FAMILIES],
        [selected[m]["peak_gpu_memory_mib"] for m in FAMILIES],
        [results[m]["latency"]["mean_ms"] for m in FAMILIES],
    ), ("Parameters (million)", "Training elapsed (min)", "Paddle peak allocated GPU MiB",
        "GPU FP32 mean latency (ms/crop)"), strict=True):
        two_bars(ax, values, title)
    save(fig, output, "fig11_efficiency")


def qualitative_figures(root, output, data_dir, chosen):
    predictions = {m: read_csv(root / "final_test" / m / "predictions.csv") for m in FAMILIES}
    indexed = {m: {row["crop_path"]: row for row in predictions[m]} for m in FAMILIES}
    cases = []
    for fam in FAMILIES:
        errors = [row for row in predictions[fam] if row["true_id"] != row["predicted_id"]]
        cases.append(sorted(errors, key=lambda row: (-float(row["confidence"]), row["crop_path"]))[:3])
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.8), layout="constrained")
    for i, fam in enumerate(FAMILIES):
        for ax, row in zip(axes[i], cases[i], strict=True):
            ax.imshow(plt.imread(data_dir / row["crop_path"]))
            ax.set_title(f"{LABEL[fam]}\n{row['true_class']} → {row['predicted_class']}\n"
                         f"confidence {float(row['confidence']):.1%}", fontsize=9)
            ax.set_axis_off()
    fig.suptitle("High-confidence test mistakes")
    save(fig, output, "fig13_error_cases")

    # Explain the same scored crop for both models so their heatmaps are comparable.
    file = cases[0][0]["crop_path"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.5), layout="constrained")
    axes[0].imshow(plt.imread(data_dir / file))
    axes[0].set_title(f"Input · {indexed[FAMILIES[0]][file]['true_class']}")
    for ax, fam in zip(axes[1:], FAMILIES, strict=True):
        heatmap = output / f"fig12_heatmap_{fam}.png"
        subprocess.run([
            sys.executable, "-B", str(ROOT / "scripts/gradcam_paddle.py"),
            str(root / chosen[fam]["experiment_id"]), "--final", "--device", "gpu:0",
            "--crop", file, "--output", str(heatmap),
        ], check=True, cwd=ROOT)
        ax.imshow(plt.imread(heatmap))
        ax.set_title(f"{LABEL[fam]} · {indexed[fam][file]['predicted_class']}")
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle("Grad-CAM for each model's predicted class on one scored test crop")
    save(fig, output, "fig12_gradcam")
    (output / "qualitative_samples.json").write_text(json.dumps({
        "gradcam_crop_path": file, "gradcam_rows": {m: indexed[m][file] for m in FAMILIES},
        "error_examples": dict(zip(FAMILIES, cases, strict=True)),
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "experiments_paddle")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.runs.resolve()
    output = (args.output or root / "figures").resolve()
    final_tables(root)
    tables = validation_tables(root)
    by_id = {row["experiment_id"]: row for row in tables["validation_runs"]}
    chosen = {entry["model"]: entry for entry in read_json(root / "final_freeze.json")["models"]}
    selected = {fam: by_id[chosen[fam]["experiment_id"]] for fam in FAMILIES}
    validation = {
        fam: {"accuracy": selected[fam]["validation_accuracy"], "macro_f1": selected[fam]["validation_macro_f1"]}
        for fam in FAMILIES
    }
    results = {fam: read_json(root / "final_test" / fam / "test_result.json") for fam in FAMILIES}
    config = read_json(root / chosen[FAMILIES[0]]["config"])
    data = (ROOT / config["dataset"]).resolve()
    names = [row["class_name"] for row in results[FAMILIES[0]]["per_class"]]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    output.mkdir(parents=True, exist_ok=False)
    dataset_figures(read_csv(data / "manifest.csv"), names, output)
    curve_figures(tables["validation_runs"], tables["validation_curves"], output)
    metrics_figures(root, selected, validation, results, output)
    qualitative_figures(root, output, data, chosen)
    print(f"Created {len(list(output.glob('fig*.svg')))} report figures in {output}")


if __name__ == "__main__":
    main()
