"""Select views and ensemble weights on validation only. Export CPU graphs."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_enhanced import (
    DATA, ROOT, build_model, prepare, read_split, save_json, sha, summarize, verify_data,
)

FLIPS = ((), (3,), (2,), (2, 3))


class InferenceGraph(nn.Module):
    """Include resizing, normalisation, and test-time flips in the graph."""

    def __init__(self, model, size, views):
        super().__init__()
        self.model = model
        self.size = size
        self.views = views

    def forward(self, rgb):
        x = prepare(rgb, self.size)
        batch = torch.cat([x.flip(d) if d else x for d in FLIPS[:self.views]])
        return self.model(batch).mean(0, keepdim=True)


def export_one(path, config, run_dir, views, sample):
    import onnxruntime as ort

    model = build_model(config["arch"], config["size"], pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    graph = InferenceGraph(model, config["size"], views).eval()
    with torch.no_grad():
        reference = graph(sample).numpy()
        torch.onnx.export(graph, sample, path, opset_version=17, dynamo=False,
                          input_names=["rgb"], output_names=["logits"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"rgb": sample.numpy()})[0]
    np.testing.assert_allclose(result, reference, atol=2e-4, rtol=2e-4)


def choose(logits, truth, names):
    # Compare the original decision rule to partial/full correction of the training
    # frequency imbalance between the two knot classes the demo frequently confuses.
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        counts = np.bincount([int(r["class_id"]) for r in csv.DictReader(f) if r["split"] == "train"])
    prior = float(np.log(counts[names.index("Live Knot")] / counts[names.index("Dead knot")]))
    rows = []
    for views in (1, 2, 4):
        means = {name: array[:views].mean(0) for name, array in logits.items()}
        candidates = [{name: 1.0} for name in means]
        for a, b in combinations(means, 2):
            candidates.extend({a: w, b: 1-w} for w in (0.25, 0.5, 0.75))
        for subset in combinations(means, 3):
            candidates.append({name: 1/3 for name in subset})
        for weights in candidates:
            base = sum(means[k] * w for k, w in weights.items())
            for bias in (0.0, prior/2, prior):
                z = base.copy()
                z[:, 1] += bias
                metrics = summarize(truth, z.argmax(1), names)
                cm = metrics["confusion_matrix"]
                focus = cm[1][4] + cm[7][4] + cm[4][7]
                score = 0.85 * metrics["accuracy"] + 0.15 * metrics["macro_f1"] - 0.1 * focus/len(truth)
                rows.append(dict(weights=weights, views=views, score=score, focus_errors=focus,
                                 dead_bias=bias, live_to_dead=cm[4][1], dead_to_live=cm[1][4],
                                 accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"]))
    return sorted(rows, key=lambda row: -row["score"])


def temperature(logits, truth):
    def nll(t):
        x = logits / t
        return np.mean(np.logaddexp.reduce(x, 1) - x[np.arange(len(x)), truth])
    return float(min(np.linspace(0.5, 2, 151), key=nll))


def review_margin(logits, truth):
    """Select a review prompt on validation. All crops still count towards accuracy."""
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    ordered = np.sort(probs, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    correct = logits.argmax(1) == truth
    for percent in range(15, 96, 5):
        keep = margin >= percent / 100
        if keep.mean() >= 0.5 and correct[keep].mean() >= 0.93:
            return percent / 100
    return 0.15


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run names under artifacts/enhanced/")
    parser.add_argument("--output", type=Path, default=ROOT / "models/enhanced")
    args = parser.parse_args()
    names, fingerprints = verify_data()
    images, valid_y, _ = read_split("valid", "cpu")
    truth = valid_y.numpy()
    base = ROOT / "artifacts/enhanced"
    configs, logits = {}, {}
    for name in args.runs:
        config = json.loads((base / name / "config.json").read_text("utf-8"))
        if config["dataset_sha256"] != fingerprints or config["names"] != names:
            raise ValueError(f"Wrong dataset for {name}")
        configs[name] = config
        logits[name] = np.load(base / name / "valid_logits.npy")
        if logits[name].shape != (4, len(truth), 8) or not np.isfinite(logits[name]).all():
            raise ValueError(f"Invalid validation logits for {name}")
    ranked = choose(logits, truth, names)
    choice = ranked[0]
    print(json.dumps(choice), flush=True)
    weights, views = choice["weights"], choice["views"]
    z = sum(logits[k][:views].mean(0) * w for k, w in weights.items())
    z[:, 1] += choice["dead_bias"]
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "selection.json", ranked)
    models = []
    for name, weight in weights.items():
        path = args.output / f"{name}.onnx"
        export_one(path, configs[name], base / name, views, images[:1])
        models.append(dict(file=path.name, sha256=sha(path), weight=weight,
                           run=configs[name], checkpoint_sha256=sha(base / name / "best.pt")))
    t = temperature(z, truth)
    save_json(args.output / "config.json", dict(names=names, models=models, views=views, dead_bias=choice["dead_bias"],
              temperature=t, review_margin=review_margin(z / t, truth), dataset_sha256=fingerprints))


if __name__ == "__main__":
    main()
