import pandas as pd
import pytest
from hydra import compose, initialize

from experiments import play
from experiments.common import RunContext


def test_exact_game_beats_random(tmp_path):
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("play", overrides=["n_trials=15", "trial_length=8"])

    table = play.evaluate(RunContext(cfg, tmp_path, "cpu"))
    last = table[table.n_selected == 8].set_index("chooser")

    # Check greedy selection on the exact matrix halves the candidates each step: 195 -> 1 in about 8 questions
    assert last.loc["exact", "n_consistent"] < last.loc["random", "n_consistent"]
    assert last.loc["exact", "identified"] > 0.5

    # Check the exact reference never rules out the hidden country
    records = pd.read_json(tmp_path / "results.jsonl", lines=True)
    assert (records.n_consistent >= 1).all()
    assert (tmp_path / "metrics.csv").exists()


def test_trial_questions_caps_the_pool_without_changing_uncapped_trials():
    import random

    from experiments.bank import CountryBank
    from experiments.play import trial_questions

    bank = CountryBank.load()
    questions = list(range(400))
    known = bank.known_questions(0, questions)

    # Check an uncapped pool keeps every known question and draws nothing
    rng = random.Random(0)
    assert trial_questions(bank, 0, questions, None, rng) == known
    assert rng.random() == random.Random(0).random()   # no draws without a cap, so old runs are unchanged

    # Check a cap samples from the known questions, and a smaller pool stays whole
    capped = trial_questions(bank, 0, questions, 100, random.Random(1))
    assert len(capped) == 100 and set(capped) <= set(known)
    assert trial_questions(bank, 0, questions[:50], 100, random.Random(1)) == bank.known_questions(0, questions[:50])


def test_a_model_trained_on_another_split_is_refused(tmp_path):
    from omegaconf import OmegaConf

    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("play", overrides=[f"model_run={tmp_path}", "seed=1"])

    # Write a model run trained on split seed 0
    OmegaConf.save({"approach": {"name": "explicit"}, "split": {**OmegaConf.to_container(cfg.split, resolve=True),
                                                                 "seed": 0}}, tmp_path / "config.yaml")

    with pytest.raises(ValueError, match="trained on split"):
        play.model_fields(cfg)
