import argparse
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from metrics import table

# Compare against the paper's values, read off its figures by eye, so they're approximate
PAPER_FIG2_ACC = {"ours": [0.765, 0.775, 0.782, 0.787, 0.792], "ict": [0.718, 0.719, 0.720, 0.720, 0.720],
                  "base": [0.560, 0.600, 0.648, 0.662, 0.665]}
PAPER_FIG4_GAIN = {("info_gain", "all"): 2.0, ("info_gain", "medium"): 7.5, ("info_gain", "hard"): 24.0,
                   ("mcts", "all"): 2.3, ("mcts", "medium"): 9.0, ("mcts", "hard"): 29.0}
PAPER_FIG5_RATIO = {("base", "all"): 0.98, ("base", "medium"): 0.98, ("base", "hard"): 0.87,
                    ("ict", "all"): 1.00, ("ict", "medium"): 1.00, ("ict", "hard"): 0.99,
                    ("ours", "all"): 1.02, ("ours", "medium"): 1.08, ("ours", "hard"): 1.24}
PAPER_FIG9_ECE2 = {1: 0.0048, 4: 0.0070, 8: 0.0071}

# Measure gains after the number of questions each paper figure uses
FIG4_QUESTIONS = 4
FIG5_QUESTIONS = 3

OURS_EIG_ALL = "ours/t9_all"  # the large meta-trained EIG run on all targets
FIG2_RUNS = {"ours": (OURS_EIG_ALL, "info_gain"), "ict": ("ict/t5_all", "similarity"),
             "base": ("base/t5_all", "random")}
SUBSETS = ("all", "medium", "hard")


class Gain(NamedTuple):
    """A method's % accuracy gain over random, pooled over seeds, with its standard deviation across seeds."""

    pct: float
    sd: float


def ours_eig_run(subset: str) -> str:
    """Return the meta-trained model's EIG run for a target subset."""
    return OURS_EIG_ALL if subset == "all" else f"ours/t5_{subset}"


def seeds(root: Path, run: str) -> list[Path]:
    """List a run's seed folders; results are laid out as <model>/<run>/<seed>/*_results.json."""
    return sorted((root / run).iterdir())


def pooled(root: Path, run: str, method: str, n: int) -> pd.Series:
    """Score a method after n questions, pooling every seed of a run, and return its metrics row."""
    metrics = table(seeds(root, run))
    return metrics[(metrics.method == method) & (metrics.n_selected == n)].iloc[0]


def per_seed(root: Path, run: str, n: int) -> pd.DataFrame:
    """Score each seed separately after n questions, returning {seed: {method: accuracy}} for seed spread."""
    accuracies = {}
    for seed_dir in seeds(root, run):
        metrics = table([seed_dir])
        accuracies[seed_dir.name] = metrics[metrics.n_selected == n].set_index("method")["accuracy"]
    return pd.DataFrame(accuracies).T


def gain(root: Path, run: str, method: str, n: int) -> Gain:
    """Compute a method's % accuracy gain over random on the same trials, pooled and as sd across seeds."""
    method_accuracy = pooled(root, run, method, n).accuracy
    random_accuracy = pooled(root, run, "random", n).accuracy
    seed_accuracies = per_seed(root, run, n)
    seed_ratios = seed_accuracies[method] / seed_accuracies["random"]
    return Gain(100 * (method_accuracy / random_accuracy - 1), 100 * (seed_ratios - 1).std())


def fig2(root: Path) -> pd.DataFrame:
    """Tabulate each model's accuracy per number of questions next to the paper's Fig 2."""
    rows = []
    for model, (run, method) in FIG2_RUNS.items():
        for n, paper in enumerate(PAPER_FIG2_ACC[model]):
            metrics = pooled(root, run, method, n)
            rows.append({"model": model, "method": method, "n_selected": n, "paper_accuracy": paper,
                         "accuracy": metrics.accuracy, "acc_sd_seeds": per_seed(root, run, n)[method].std(),
                         "nll": metrics.nll, "brier": metrics.brier, "n_predictions": metrics.n_predictions})
    return pd.DataFrame(rows)


def fig4(root: Path) -> pd.DataFrame:
    """Tabulate EIG and MCTS gains over random per target subset next to the paper's Fig 4."""
    rows = []
    for subset in SUBSETS:
        # Take EIG from the large runs; MCTS only exists in the small paired runs
        for method, run in (("info_gain", ours_eig_run(subset)), ("mcts", f"ours/mcts_{subset}")):
            method_gain = gain(root, run, method, FIG4_QUESTIONS)
            rows.append({"targets": subset, "method": method, "paper_gain_pct": PAPER_FIG4_GAIN[method, subset],
                         "gain_pct": method_gain.pct, "sd_seeds": method_gain.sd, "run": run})
    return pd.DataFrame(rows)


def fig5(root: Path) -> pd.DataFrame:
    """Tabulate the EIG / random accuracy ratio per model and subset next to the paper's Fig 5."""
    rows = []
    for model in ("base", "ict", "ours"):
        for subset in SUBSETS:
            run = ours_eig_run(subset) if model == "ours" else f"{model}/t4_{subset}"
            eig_gain = gain(root, run, "info_gain", FIG5_QUESTIONS)
            rows.append({"model": model, "targets": subset, "paper_ratio": PAPER_FIG5_RATIO[model, subset],
                         "ratio": 1 + eig_gain.pct / 100, "sd_seeds": eig_gain.sd / 100, "run": run})
    return pd.DataFrame(rows)


def fig9(root: Path) -> pd.DataFrame:
    """Tabulate the meta-trained model's ECE2 at a few question counts next to the paper's Fig 9."""
    rows = []
    for n, paper in PAPER_FIG9_ECE2.items():
        metrics = pooled(root, OURS_EIG_ALL, "info_gain", n)
        rows.append({"n_selected": n, "paper_ece2": paper, "ece2": metrics.ece2,
                     "confidence": metrics.confidence, "accuracy": metrics.accuracy})
    return pd.DataFrame(rows)


def main() -> None:
    """Compare our Twenty Questions eval results with the paper's figures, printing and optionally saving CSVs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    for name, make in (("fig2", fig2), ("fig4", fig4), ("fig5", fig5), ("fig9", fig9)):
        comparison = make(args.results)
        print(f"== {name}\n{comparison.round(4).to_string(index=False)}\n")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            comparison.round(4).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
