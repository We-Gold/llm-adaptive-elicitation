"""Rebuild runs.csv, one row per run and method, from every run folder under outputs/ and multirun/.

    python -m experiments.index

Rebuilt from scratch each time, so parallel Slurm jobs and folders copied back from Turing never conflict.
"""
import json

import pandas as pd

from experiments.paths import ROOT

INFO = ["started", "status", "model", "dataset", "proportion", "n_trials", "seed", "duration_s", "host", "gpu",
        "git_commit", "git_dirty", "wandb_url", "error"]
SHOWN = ["started", "status", "model", "dataset", "method", "proportion", "n_trials", "seed", "acc_start",
         "accuracy", "ece2", "run"]


def rows():
    for info_file in sorted(p for d in ("outputs", "multirun") for p in (ROOT / d).rglob("run_info.json")):
        run_dir = info_file.parent
        info = json.loads(info_file.read_text())
        base = {k: info.get(k) for k in INFO} | {"run": str(run_dir.relative_to(ROOT))}
        base["git_commit"] = (base["git_commit"] or "")[:7]
        metrics = run_dir / "metrics.csv"
        if not metrics.exists():
            yield base
            continue
        table = pd.read_csv(metrics)
        for method, steps in table.groupby("method", sort=False):
            first, last = steps.iloc[0], steps.iloc[-1]
            yield base | {"method": method, "questions": int(last.n_selected), "acc_start": first.accuracy,
                          "accuracy": last.accuracy, "nll": last.nll, "brier": last.brier, "ece2": last.ece2}


def build():
    df = pd.DataFrame(rows())
    if df.empty:
        print("no runs yet under outputs/ or multirun/")
        return df
    df = df.sort_values("started", ascending=False)
    df.to_csv(ROOT / "runs.csv", index=False)
    return df


if __name__ == "__main__":
    df = build()
    if not df.empty:
        with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_colwidth", 60):
            print(df[[c for c in SHOWN if c in df]].head(30).round(3).to_string(index=False))
        print(f"\n{len(df)} rows; all columns in runs.csv")
