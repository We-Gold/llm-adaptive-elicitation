import json

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize

from experiments import context, play, report, results
from experiments.common import RunContext


def test_ig_ratio_pools_trials():
    # Summed chosen over summed best: the small trial counts in proportion to how much it could gain
    assert results.ig_ratio(np.array([1.0, 0.0]), np.array([2.0, 0.1])) == pytest.approx(1 / 2.1)


def write_run(run_dir, kind, model, **info):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_info.json").write_text(json.dumps({"status": "done", "kind": kind, "model": model, **info}))


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """An experiment "demo" with an oracle context run and an oracle play run, under a temporary outputs/."""
    monkeypatch.setattr(results, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(report, "RESULTS", tmp_path / "results")
    demo = tmp_path / "outputs" / "demo"
    with initialize(version_base=None, config_path="../conf"):
        context_cfg = compose("context", overrides=["elicitor=oracle", "n_trials=6", "context_lengths=[0,3,6]"])
        play_cfg = compose("play", overrides=["elicitor=oracle", "n_trials=5", "trial_length=3",
                                              "methods=[random,model_ig]"])
    for name, cfg, module in (("context_oracle", context_cfg, context), ("play_oracle", play_cfg, play)):
        write_run(demo / name, name.split("_")[0], "oracle", n_trials=cfg.n_trials, eval_split="test",
                  overrides=["elicitor=oracle", "experiment_name=demo", f"n_trials={cfg.n_trials}"])
        (demo / name / "config.yaml").write_text(json.dumps({"eval_split": "test", "elicitor": {"name": "oracle"}}))
        module.evaluate(RunContext(cfg, demo / name, "cpu"))
    return demo


def test_context_summary_scores_the_oracle_perfectly(outputs):
    per_length, overall = results.context_summary(results.Run.load(outputs / "context_oracle"))
    assert list(per_length.n_context) == [0, 3, 6] and (per_length.n_trials == 6).all()
    assert np.allclose(per_length[["ig_ratio", "ig_ratio_lo", "ig_ratio_hi"]], 1)
    assert (per_length.random_ratio < 1).all() and (per_length.random_ratio_lo <= per_length.random_ratio).all()
    assert overall["ig_ratio"] == pytest.approx(1) and overall["max_context"] == results.SUMMARY_MAX_CONTEXT

    # The run's own metrics.csv uses the same pooled definition
    metrics = pd.read_csv(outputs / "context_oracle" / "metrics.csv")
    assert np.allclose(metrics.random_ratio, per_length.random_ratio)


def test_play_summary_counts_countries_left_and_identified(outputs):
    summary = results.play_summary(results.Run.load(outputs / "play_oracle"))
    games = pd.read_json(outputs / "play_oracle" / "results.jsonl", lines=True)
    oracle = summary[summary.method == "model_ig"].set_index("n_selected")
    last = games[(games.method == "model_ig") & (games.n_selected == 3)]
    assert oracle.loc[3, "n_consistent"] == pytest.approx(last.n_consistent.mean())
    assert oracle.loc[3, "identified"] == pytest.approx((last.n_consistent == 1).mean())
    assert (oracle.n_consistent_lo <= oracle.n_consistent).all() and (oracle.n_consistent <= oracle.n_consistent_hi).all()
    assert oracle.n_consistent.is_monotonic_decreasing


def test_varying_settings_lists_only_what_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "OUTPUTS", tmp_path)
    for eps in (0.1, 0.2):
        write_run(tmp_path / "demo" / f"eps-{eps}", "context", "explicit",
                  overrides=["n_trials=100", "elicitor.run_dir=outputs/x", f"elicitor.eps={eps}"])
    runs = results.find_runs("demo")
    assert results.varying_settings(runs) == ["elicitor.eps"]
    assert runs[0].settings == {"n_trials": 100, "elicitor.eps": 0.1}


def test_report_writes_csvs_and_markdown(outputs):
    out = report.build("demo")
    report.write_index()
    # (no costs.csv: costs are recorded in run_info.json by run_experiment, which these runs skip)
    assert {path.name for path in out.iterdir()} == {"runs.csv", "context.csv", "context_summary.csv", "play.csv",
                                                     "REPORT.md"}
    markdown = (out / "REPORT.md").read_text()
    for heading in ("## Context", "### IG ratio by answered questions", "## Play", "### After 3 questions"):
        assert heading in markdown
    assert "1.000 [1.000, 1.000]" in markdown   # the oracle's IG ratio, with its interval

    # Every CSV joins to runs.csv on run, and the index describes every file
    runs = pd.read_csv(out / "runs.csv")
    assert set(pd.read_csv(out / "play.csv").run) <= set(runs.run)
    index = (report.RESULTS / "README.md").read_text()
    assert "[demo](demo/REPORT.md)" in index and all(f"### {name}" in index for name in report.COLUMNS)

    # Rebuilding unchanged runs gives the same files
    before = {path.name: path.read_text() for path in out.iterdir()}
    report.build("demo")
    assert before == {path.name: path.read_text() for path in out.iterdir()}


def write_tuned_run(outputs_dir, name, block_losses):
    """A training run with a best checkpoint per setting, each with its val examples' losses."""
    run_dir = outputs_dir / "tune" / name
    info = {}
    for setting, losses in block_losses.items():
        info |= {f"best_val_loss_{setting}": float(np.mean(losses)), f"best_step_{setting}": 100}
        (run_dir / "checkpoints" / f"best_{setting}").mkdir(parents=True)
        (run_dir / "checkpoints" / f"best_{setting}" / "val_losses.json").write_text(json.dumps({setting: losses}))
    write_run(run_dir, "train", None, task="implicit", **info)
    return results.Run.load(run_dir)


def test_select_per_setting_switches_only_when_clearly_better(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "OUTPUTS", tmp_path)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.4, 500)
    shared = write_tuned_run(tmp_path, "lr1", {"A": list(base), "B": list(base), "C": list(base)})
    # Better on A by a clear margin, about equal on B (noise), worse on C; worse on average
    noise = rng.normal(0, 0.05, 500)
    other = write_tuned_run(tmp_path, "lr2", {"A": list(base - 0.05), "B": list(base + noise - noise.mean() - 0.0005),
                                              "C": list(base + 0.2)})
    table = results.select_per_setting([shared, other]).set_index("setting")
    assert (table.shared_run == "lr1").all()
    assert table.loc["A", "chosen_run"] == "lr2" and table.loc["A", "difference_lo"] > 0
    assert table.loc["B", "best_run"] == "lr2" and table.loc["B", "chosen_run"] == "lr1"   # within noise
    assert table.loc["C", "chosen_run"] == "lr1" and np.isnan(table.loc["C", "difference"])
    assert (table.checkpoint == ["best_A", "best_B", "best_C"]).all()
