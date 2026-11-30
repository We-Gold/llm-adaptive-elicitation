"""Rank an experiment's tuning runs: every context run, with the settings of it and its trained model.

    uv run --group experiments python -m experiments.sweep tune [--max-context 10]

Each row is one context run, scored by its mean ig_ratio over context lengths 0..max_context (on whatever split it
was run on: tune on val). Writes outputs/<experiment>/sweep.csv and prints the best settings per model.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from experiments.common import load_run_config
from experiments.paths import ROOT

# The training and elicitor settings a tuning sweep varies, shown for every run
SETTINGS = {"lr": "optim.lr", "label_smoothing": "task.label_smoothing", "max_len": "task.history.max_len"}


def run_row(context_dir: Path, max_context: int) -> dict | None:
    """Summarize one finished context run and the model it scored, or None if it hasn't finished."""
    info = json.loads((context_dir / "run_info.json").read_text())
    if info.get("kind") != "context" or info.get("status") != "done":
        return None
    cfg = load_run_config(context_dir)
    metrics = pd.read_csv(context_dir / "metrics.csv")
    shown = metrics[metrics.n_context <= max_context]
    row = {"model": cfg.elicitor.name, "eval_split": cfg.eval_split, "eps": cfg.elicitor.get("eps"),
           "ig_ratio": shown.ig_ratio.mean(), "spearman": shown.spearman.mean(),
           "random_ratio": shown.random_ratio.mean(), "accuracy": shown.get("accuracy", pd.Series()).mean(),
           "nll": shown.get("nll", pd.Series()).mean(), "run": str(context_dir.relative_to(ROOT))}

    # Add the trained model's settings and how training went
    train_dir = ROOT / cfg.elicitor.run_dir
    train_cfg = load_run_config(train_dir)
    train_info = json.loads((train_dir / "run_info.json").read_text())
    row |= {name: OmegaConf.select(train_cfg, key) for name, key in SETTINGS.items()}
    row |= {"best_val_loss": train_info.get("best_val_loss"), "best_step": train_info.get("best_step")}
    return row


def build(experiment: str, max_context: int = 10) -> pd.DataFrame:
    """Rank every finished context run of the experiment, best first, writing sweep.csv."""
    root = ROOT / "outputs" / experiment
    rows = [run_row(path.parent, max_context) for path in sorted(root.rglob("run_info.json"))]
    table = pd.DataFrame([row for row in rows if row is not None])
    if table.empty:
        return table
    table = table.sort_values(["model", "ig_ratio"], ascending=[True, False])
    table.to_csv(root / "sweep.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help="folder under outputs/")
    parser.add_argument("--max-context", type=int, default=10, help="average ig_ratio over context lengths 0..this")
    args = parser.parse_args()
    table = build(args.experiment, args.max_context)
    if table.empty:
        print(f"no finished context runs under outputs/{args.experiment}/")
        return
    columns = ["model", "eval_split", "lr", "label_smoothing", "eps", "ig_ratio", "spearman", "accuracy", "nll",
               "best_val_loss", "best_step"]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table[columns].round(4).to_string(index=False))
        print("\nbest per model:")
        print(table.groupby("model").head(1)[columns].round(4).to_string(index=False))
    print(f"\n{len(table)} runs; all columns in outputs/{args.experiment}/sweep.csv")


if __name__ == "__main__":
    main()
