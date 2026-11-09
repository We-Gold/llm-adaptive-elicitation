"""Compare our Twenty Questions eval results with the paper's figures.

    python scripts/compare_paper.py results --out replication

`results` is laid out as slurm/make_eval_tasks.py writes it: <model>/<run>/<seed>/*_results.json.
Paper values are read off its figures by eye, so they're approximate.
"""
import argparse
from pathlib import Path

import pandas as pd

from metrics import table

PAPER_FIG2_ACC = {"ours": [0.765, 0.775, 0.782, 0.787, 0.792], "ict": [0.718, 0.719, 0.720, 0.720, 0.720],
                  "base": [0.560, 0.600, 0.648, 0.662, 0.665]}
PAPER_FIG4_GAIN = {("info_gain", "all"): 2.0, ("info_gain", "medium"): 7.5, ("info_gain", "hard"): 24.0,
                   ("mcts", "all"): 2.3, ("mcts", "medium"): 9.0, ("mcts", "hard"): 29.0}
PAPER_FIG5_RATIO = {("base", "all"): 0.98, ("base", "medium"): 0.98, ("base", "hard"): 0.87,
                    ("ict", "all"): 1.00, ("ict", "medium"): 1.00, ("ict", "hard"): 0.99,
                    ("ours", "all"): 1.02, ("ours", "medium"): 1.08, ("ours", "hard"): 1.24}
PAPER_FIG9_ECE2 = {1: 0.0048, 4: 0.0070, 8: 0.0071}
FIG2_RUNS = {"ours": ("ours/t9_all", "info_gain"), "ict": ("ict/t5_all", "similarity"), "base": ("base/t5_all", "random")}
SUBSETS = ("all", "medium", "hard")


def seeds(root, run):
    return sorted((root / run).iterdir())


def pooled(root, run, method, n):
    t = table(seeds(root, run))
    return t[(t.method == method) & (t.n_selected == n)].iloc[0]


def per_seed(root, run, n):
    """{seed: {method: accuracy}} at n questions selected, for seed-to-seed spread."""
    out = {}
    for d in seeds(root, run):
        t = table([d])
        out[d.name] = t[t.n_selected == n].set_index("method")["accuracy"]
    return pd.DataFrame(out).T


def gain(root, run, method, n):
    """% accuracy gain of method over random on the same trials: pooled value and sd across seeds."""
    value = 100 * (pooled(root, run, method, n).accuracy / pooled(root, run, "random", n).accuracy - 1)
    s = per_seed(root, run, n)
    return value, 100 * (s[method] / s["random"] - 1).std()


def fig2(root):
    rows = []
    for model, (run, method) in FIG2_RUNS.items():
        for n, paper in enumerate(PAPER_FIG2_ACC[model]):
            p = pooled(root, run, method, n)
            rows.append({"model": model, "method": method, "n_selected": n, "paper_accuracy": paper,
                         "accuracy": p.accuracy, "acc_sd_seeds": per_seed(root, run, n)[method].std(),
                         "nll": p.nll, "brier": p.brier, "n_predictions": p.n_predictions})
    return pd.DataFrame(rows)


def fig4(root):
    rows = []
    for sub in SUBSETS:
        # EIG from the large runs; MCTS only exists in the small paired runs
        eig_run = "ours/t9_all" if sub == "all" else f"ours/t5_{sub}"
        for method, run in (("info_gain", eig_run), ("mcts", f"ours/mcts_{sub}")):
            value, sd = gain(root, run, method, 4)
            rows.append({"targets": sub, "method": method, "paper_gain_pct": PAPER_FIG4_GAIN[method, sub],
                         "gain_pct": value, "sd_seeds": sd, "run": run})
    return pd.DataFrame(rows)


def fig5(root):
    rows = []
    for model in ("base", "ict", "ours"):
        for sub in SUBSETS:
            run = f"{model}/t4_{sub}" if model != "ours" else ("ours/t9_all" if sub == "all" else f"ours/t5_{sub}")
            value, sd = gain(root, run, "info_gain", 3)
            rows.append({"model": model, "targets": sub, "paper_ratio": PAPER_FIG5_RATIO[model, sub],
                         "ratio": 1 + value / 100, "sd_seeds": sd / 100, "run": run})
    return pd.DataFrame(rows)


def fig9(root):
    rows = []
    for n, paper in PAPER_FIG9_ECE2.items():
        p = pooled(root, "ours/t9_all", "info_gain", n)
        rows.append({"n_selected": n, "paper_ece2": paper, "ece2": p.ece2,
                     "confidence": p.confidence, "accuracy": p.accuracy})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for name, make in (("fig2", fig2), ("fig4", fig4), ("fig5", fig5), ("fig9", fig9)):
        df = make(args.results)
        print(f"== {name}\n{df.round(4).to_string(index=False)}\n")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            df.round(4).to_csv(args.out / f"{name}.csv", index=False)
