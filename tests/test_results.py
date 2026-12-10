import json

import numpy as np
import pandas as pd
import pytest
import yaml
from hydra import compose, initialize

from experiments import context, decisions, play, report, results
from experiments.common import RunContext
from experiments.pipeline import plan


def test_ig_ratio_pools_trials():
    # Check the ratio pools summed chosen over summed best, so the small trial counts in proportion to how much it
    # could gain
    assert results.ig_ratio(np.array([1.0, 0.0]), np.array([2.0, 0.1])) == pytest.approx(1 / 2.1)


def write_run(run_dir, kind, model, **info):
    """Write a finished run's run_info.json to run_dir."""

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_info.json").write_text(json.dumps({"status": "done", "kind": kind, "model": model, **info}))


DEMO = {"question": "Does the report show the exact reference?",
        "evaluate": {"references": ["exact"], "eval_split": "test", "setting": "new_questions", "rule": "country_ig",
                     "play": {"n_trials": 5, "trial_length": 3, "choosers": ["random", "model"]},
                     "context": {"n_trials": 6, "context_lengths": [0, 3, 6]}}}


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Run an experiment "demo" that evaluates the exact reference in play and context under a temporary outputs/,
    and return its outputs folder."""

    # Point outputs, results and experiment specs at the temporary directory
    monkeypatch.setattr(results, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(report, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(decisions, "EXPERIMENTS", tmp_path / "experiment")

    # Write the experiment spec and plan its runs
    (tmp_path / "experiment").mkdir()
    (tmp_path / "experiment" / "demo.yaml").write_text(yaml.safe_dump(DEMO))
    runs = plan("demo", decisions.load_experiment("demo"), out_root=results.OUTPUTS)

    # Run each planned evaluation, writing the files run_experiment would
    with initialize(version_base=None, config_path="../conf"):
        # Compose, record and evaluate each planned run
        for run in runs:
            cfg = compose(run.program, overrides=run.settings)
            write_run(run.run_dir, run.program, None, approach="exact", n_trials=cfg.n_trials, eval_split="test",
                      setting="new_questions", rule="country_ig")
            (run.run_dir / "config.yaml").write_text(json.dumps({"eval_split": "test", "model_run": None}))
            {"play": play, "context": context}[run.program].evaluate(RunContext(cfg, run.run_dir, "cpu"))

    return tmp_path / "outputs" / "demo"


def test_context_summary_scores_the_exact_reference_perfectly(outputs):
    per_length, overall = results.context_summary(results.Run.load(outputs / "context" / "exact"))

    assert list(per_length.n_context) == [0, 3, 6] and (per_length.n_trials == 6).all()
    assert np.allclose(per_length[["ig_ratio", "ig_ratio_lo", "ig_ratio_hi"]], 1)
    assert (per_length.random_ratio < 1).all() and (per_length.random_ratio_lo <= per_length.random_ratio).all()
    assert overall["ig_ratio"] == pytest.approx(1) and overall["max_context"] == results.SUMMARY_MAX_CONTEXT

    # Check the run's own metrics.csv uses the same pooled definition
    metrics = pd.read_csv(outputs / "context" / "exact" / "metrics.csv")
    assert np.allclose(metrics.random_ratio, per_length.random_ratio)


def test_play_summary_counts_countries_left_and_identified(outputs):
    summary = results.play_summary(results.Run.load(outputs / "play" / "exact"))
    games = pd.read_json(outputs / "play" / "exact" / "results.jsonl", lines=True)
    exact = summary[summary.chooser == "model"].set_index("n_selected")
    last = games[(games.chooser == "model") & (games.n_selected == 3)]

    # Check the summary's last step matches the games, with intervals around a falling count
    assert exact.loc[3, "n_consistent"] == pytest.approx(last.n_consistent.mean())
    assert exact.loc[3, "identified"] == pytest.approx((last.n_consistent == 1).mean())
    assert (exact.n_consistent_lo <= exact.n_consistent).all() and (exact.n_consistent <= exact.n_consistent_hi).all()
    assert exact.n_consistent.is_monotonic_decreasing


def test_report_writes_csvs_and_markdown(outputs):
    out = report.build("demo")
    report.write_index()

    # Expect no costs.csv: costs are recorded in run_info.json by run_experiment, which these runs skip
    assert {path.name for path in out.iterdir()} == {"runs.csv", "context.csv", "context_summary.csv", "play.csv",
                                                     "REPORT.md"}

    # Check the report has every section and the exact reference's scores
    markdown = (out / "REPORT.md").read_text()

    # Check each expected heading is present
    for heading in ("> Does the report show the exact reference?", "## Context", "### IG ratio by answered questions",
                    "## Play", "### After 3 questions"):
        assert heading in markdown

    assert "2 of 2 planned runs finished" in markdown
    assert "1.000 [1.000, 1.000]" in markdown   # the exact reference's IG ratio, with its interval

    # Check every CSV joins to runs.csv on run, and the index describes every file
    runs = pd.read_csv(out / "runs.csv")
    assert set(pd.read_csv(out / "play.csv").run) <= set(runs.run)
    index = (report.RESULTS / "README.md").read_text()
    assert "[demo](demo/REPORT.md)" in index and all(f"### {name}" in index for name in report.COLUMNS)

    # Check rebuilding unchanged runs gives the same files
    before = {path.name: path.read_text() for path in out.iterdir()}
    report.build("demo")
    assert before == {path.name: path.read_text() for path in out.iterdir()}


def test_auroc():
    from experiments.results import auroc

    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert np.isnan(auroc([0.3, 0.4], [0, 0]))
