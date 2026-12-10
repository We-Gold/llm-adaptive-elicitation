import pandas as pd
from hydra import compose, initialize

from experiments import context
from experiments.common import RunContext


def run_exact(tmp_path, policy):
    """Run the context experiment with the exact elicitor and return its metrics, indexed by context length."""

    tmp_path.mkdir(exist_ok=True)

    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("context", overrides=["n_trials=6", "context_lengths=[0,3,6]",
                                            f"context_policy={policy}"])

    return context.evaluate(RunContext(cfg, tmp_path, "cpu")).set_index("n_context")


def test_exact_matches_itself_at_every_context_length(tmp_path):
    table = run_exact(tmp_path, "random")

    # Check the exact elicitor matches itself and beats random
    assert list(table.index) == [0, 3, 6]
    assert (table.ig_ratio == 1).all() and (table.top1 == 1).all() and (table.regret == 0).all()
    assert (table.random_ratio < 1).all()

    # Check longer contexts leave fewer countries and extend the shorter ones
    assert table.n_consistent.is_monotonic_decreasing
    records = pd.read_json(tmp_path / "results.jsonl", lines=True)
    assert (records.groupby("trial").n_candidates.diff().dropna() == -3).all()


def test_exact_context_narrows_faster_than_random(tmp_path):
    random_table = run_exact(tmp_path / "random", "random")
    exact_table = run_exact(tmp_path / "exact", "exact")

    assert exact_table.loc[6, "n_consistent"] < random_table.loc[6, "n_consistent"]
