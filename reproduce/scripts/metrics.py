"""Metrics for run_eval.py output. Usage: python scripts/metrics.py results/ours/all_t9/seed* --out metrics.csv"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def accuracy(probs, labels):
    return float((probs.argmax(1) == labels).mean())


def nll(probs, labels):
    # the paper's "perplexity": its plots go below 1, which true perplexity can't
    return float(-np.log(probs[np.arange(len(labels)), labels]).mean())


def brier(probs, labels):
    # averaged over answer choices, which is the only reading that fits the paper's plotted scale
    return float(((probs - np.eye(probs.shape[1])[labels]) ** 2).mean())


def ece(probs, labels, bins=10, p=1):
    conf, correct = probs.max(1), probs.argmax(1) == labels
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        in_bin = idx == b
        if in_bin.any():
            total += in_bin.mean() * abs(conf[in_bin].mean() - correct[in_bin].mean()) ** p
    return float(total ** (1 / p))


def collect(paths):
    """{method: {n_selected: (probs, labels)}}, pooled over every results file under paths."""
    pooled = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for path in paths:
        files = [path] if path.is_file() else sorted(path.glob("*_results.json"))
        for file in files:
            for method, trials in json.load(open(file)).items():
                for trial in trials:
                    for key, value in trial.items():
                        if key.isdigit():
                            pooled[method][int(key)][0].extend(value)
                            pooled[method][int(key)][1].extend(trial["Correct Answers"])
    return {m: {n: (np.array(p), np.array(l)) for n, (p, l) in steps.items()} for m, steps in pooled.items()}


def table(paths):
    rows = []
    for method, steps in collect(paths).items():
        for n, (probs, labels) in sorted(steps.items()):
            rows.append({"method": method, "n_selected": n, "n_predictions": len(labels),
                         "accuracy": accuracy(probs, labels), "nll": nll(probs, labels),
                         "brier": brier(probs, labels), "ece": ece(probs, labels),
                         "ece2": ece(probs, labels, p=2), "confidence": float(probs.max(1).mean())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    df = table(args.paths)
    print(df.round(4).to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)
