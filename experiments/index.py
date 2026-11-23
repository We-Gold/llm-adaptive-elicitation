import json
from pathlib import Path

import pandas as pd

from experiments.paths import ROOT

INFO_COLUMNS = ["started", "status", "experiment", "kind", "model", "dataset", "proportion", "n_trials", "seed",
                "duration_s", "host", "gpu", "git_commit", "git_dirty", "wandb_url", "error"]
METRIC_COLUMNS = ["accuracy", "nll", "brier", "ece2", "n_consistent", "identified", "top1"]
SHOWN_COLUMNS = ["started", "status", "experiment", "kind", "model", "dataset", "method", "n_trials", "seed",
                 "acc_start", "accuracy", "ece2", "identified", "best_val_loss", "run"]


def run_rows(run_dir: Path) -> list[dict]:
    """Summarize one run folder as runs.csv rows: one per method for evaluations, one for training."""
    info = json.loads((run_dir / "run_info.json").read_text())
    base = {key: info.get(key) for key in INFO_COLUMNS} | {"run": str(run_dir.relative_to(ROOT))}
    base["git_commit"] = (base["git_commit"] or "")[:7]

    # Report a training run's best validation loss
    if info.get("kind") == "train":
        return [base | {"best_val_loss": info.get("best_val_loss"), "best_step": info.get("best_step")}]

    # Report each evaluated method's metrics after the last question
    metrics = run_dir / "metrics.csv"
    if not metrics.exists():
        return [base]
    rows = []
    for method, steps in pd.read_csv(metrics).groupby("method", sort=False):
        first, last = steps.iloc[0], steps.iloc[-1]
        rows.append(base | {"method": method, "questions": int(last.n_selected), "acc_start": first.get("accuracy"),
                            **{column: last.get(column) for column in METRIC_COLUMNS}})
    return rows


def build() -> pd.DataFrame:
    """Rebuild runs.csv from every run folder under outputs/.

    Rebuilt from scratch each time, so parallel Slurm jobs and folders copied back from Turing never conflict.
    """
    info_files = sorted((ROOT / "outputs").rglob("run_info.json"))
    runs = pd.DataFrame([row for path in info_files for row in run_rows(path.parent)])
    if runs.empty:
        print("no runs yet under outputs/")
        return runs
    runs = runs.sort_values("started", ascending=False)
    runs.to_csv(ROOT / "runs.csv", index=False)
    return runs


if __name__ == "__main__":
    runs = build()
    if not runs.empty:
        with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_colwidth", 60):
            print(runs[[c for c in SHOWN_COLUMNS if c in runs]].head(30).round(3).to_string(index=False))
        print(f"\n{len(runs)} rows; all columns in runs.csv")
