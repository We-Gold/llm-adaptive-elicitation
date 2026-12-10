import pytest
import yaml
from omegaconf import OmegaConf

from experiments import decisions


@pytest.fixture
def experiments(tmp_path, monkeypatch):
    """Write experiments a -> b -> c (c depends on b, b on a), and an unrelated one, to a temporary
    conf/experiment/, with a written decision for b."""

    # Point the experiment and results folders at the temporary directory
    monkeypatch.setattr(decisions, "EXPERIMENTS", tmp_path / "experiment")
    monkeypatch.setattr(decisions, "RESULTS", tmp_path / "results")
    (tmp_path / "experiment").mkdir()

    # Write each experiment's spec
    specs = {"a": {"conclusion": {"implicit": {"format": "transcript"}, "reason": "clearer"}},
             "b": {"depends_on": ["a"], "decide": {"lr": "lowest_val_loss"}},
             "c": {"depends_on": ["b"]}, "unrelated": {}}

    # Save each spec as its experiment's YAML file
    for name, spec in specs.items():
        (tmp_path / "experiment" / f"{name}.yaml").write_text(yaml.safe_dump(spec))

    # Write b's decision as its runs would
    (tmp_path / "results" / "b").mkdir(parents=True)
    decisions.decisions_path("b").write_text(yaml.safe_dump({"llama1b": {"explicit": {"lr": 3.0e-4}}}))


def resolve(value, experiment):
    """Resolve a config value as it would be inside this experiment's run."""
    return OmegaConf.create({"experiment_name": experiment, "value": value}).value


def test_decisions_come_from_conclusions_and_rules_of_upstream_experiments(experiments):
    assert resolve("${decision:a,implicit,format}", "c") == "transcript"   # through b
    assert resolve("${decision:b,llama1b,explicit,lr}", "c") == 3.0e-4

    # Check each used decision records its value and where it came from
    assert decisions.USED["b.llama1b.explicit.lr"]["value"] == 3.0e-4
    assert decisions.USED["b.llama1b.explicit.lr"]["from"].endswith("results/b/decisions.yaml")
    assert decisions.USED["a.implicit.format"]["from"] == "conf/experiment/a.yaml conclusion"

    assert resolve("${decision:a,implicit,format}", None) == "transcript"   # a run outside any experiment


def test_a_run_may_only_read_decisions_of_experiments_it_depends_on(experiments):
    with pytest.raises(Exception, match="doesn't depend on it"):
        resolve("${decision:a,implicit,format}", "unrelated")


def test_a_missing_decision_says_where_it_would_come_from(experiments):
    with pytest.raises(Exception, match="no decision b.llama8b.explicit.lr"):
        resolve("${decision:b,llama8b,explicit,lr}", "c")


def test_lowest_val_loss_picks_per_group_of_the_other_varied_factors():
    def run(backbone, approach, lr, loss):
        """Build a finished training run's record."""
        return {"factors": {"backbone": backbone, "approach": approach, "approach.lr": lr, "seed": 0},
                "info": {"best_val_loss": loss}}

    trained = [run("llama1b", "explicit", 1e-4, 0.3), run("llama1b", "explicit", 3e-4, 0.2),
               run("llama1b", "implicit", 1e-4, 0.1), run("llama1b", "implicit", 3e-4, 0.4)]

    chosen = decisions.decide(trained, ["backbone", "approach", "approach.lr"], "approach.lr", "lowest_val_loss")
    assert chosen == {"llama1b": {"explicit": {"lr": 3e-4}, "implicit": {"lr": 1e-4}}}


def test_written_decisions_are_read_back(experiments):
    trained = [{"factors": {"approach.lr": lr}, "info": {"best_val_loss": loss}} for lr, loss in ((1e-4, 2), (1e-3, 1))]

    assert decisions.write_decisions("b", trained, ["approach.lr"]) == {"lr": 1e-3}
    assert resolve("${decision:b,lr}", "c") == 1e-3


def test_a_group_with_an_unfinished_run_is_not_decided_yet():
    def run(backbone, lr, loss):
        """Build a training run's record, unfinished when loss is None."""
        return {"factors": {"backbone": backbone, "approach.lr": lr}, "info": None if loss is None else
                {"best_val_loss": loss}}

    trained = [run("llama1b", 1e-4, 0.3), run("llama1b", 3e-4, 0.2), run("llama8b", 1e-4, 0.1), run("llama8b", 3e-4, None)]

    assert decisions.decide(trained, ["backbone", "approach.lr"], "approach.lr", "lowest_val_loss") == \
        {"llama1b": {"lr": 3e-4}}
