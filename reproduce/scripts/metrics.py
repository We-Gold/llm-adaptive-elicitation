import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    """Return the share of predictions whose most likely answer is the correct one."""
    return float((probs.argmax(1) == labels).mean())


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Return the mean negative log-likelihood of the correct answer.

    This is the paper's "perplexity": its plots go below 1, which true perplexity can't.
    """
    correct_probs = probs[np.arange(len(labels)), labels]
    return float(-np.log(correct_probs).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Return the squared error against the one-hot answer, averaged over answer choices.

    Averaging over choices is the only reading that fits the paper's plotted scale.
    """
    one_hot = np.eye(probs.shape[1])[labels]
    return float(((probs - one_hot) ** 2).mean())


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10, p: float = 1) -> float:
    """Return the expected calibration error over equal-width confidence bins, with an L`p` norm (p=2: ECE2)."""
    confidence, correct = probs.max(1), probs.argmax(1) == labels
    bin_of = np.minimum((confidence * bins).astype(int), bins - 1)

    # Weight each bin's |confidence - accuracy|^p gap by its share of predictions
    total = 0.0
    for bin_index in range(bins):
        in_bin = bin_of == bin_index
        if in_bin.any():
            gap = abs(confidence[in_bin].mean() - correct[in_bin].mean())
            total += in_bin.mean() * gap ** p
    return float(total ** (1 / p))


def collect(paths: list[Path]) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Pool every results file under paths into {method: {n_selected: (probs, labels)}}."""
    pooled = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for path in paths:
        files = [path] if path.is_file() else sorted(path.glob("*_results.json"))
        for file in files:
            # Pool each trial's predictions under the number of questions selected so far
            for method, trials in json.load(open(file)).items():
                for trial in trials:
                    for key, value in trial.items():
                        if key.isdigit():
                            pooled[method][int(key)][0].extend(value)
                            pooled[method][int(key)][1].extend(trial["Correct Answers"])
    return {method: {n_selected: (np.array(probs), np.array(labels))
                     for n_selected, (probs, labels) in steps.items()}
            for method, steps in pooled.items()}


def table(paths: list[Path]) -> pd.DataFrame:
    """Score run_eval.py output pooled over paths, returning one metrics row per (method, n_selected)."""
    rows = []
    for method, steps in collect(paths).items():
        for n_selected, (probs, labels) in sorted(steps.items()):
            rows.append({"method": method, "n_selected": n_selected, "n_predictions": len(labels),
                         "accuracy": accuracy(probs, labels), "nll": nll(probs, labels),
                         "brier": brier(probs, labels), "ece": ece(probs, labels),
                         "ece2": ece(probs, labels, p=2), "confidence": float(probs.max(1).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    """Print the metrics table of the given results files or folders, optionally saving it as CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    metrics = table(args.paths)
    print(metrics.round(4).to_string(index=False))
    if args.out:
        metrics.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
