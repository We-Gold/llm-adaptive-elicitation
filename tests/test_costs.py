import random

import pandas as pd
import pytest
import torch
from hydra import compose, initialize

from experiments import play
from experiments.bank import CountryBank
from experiments.common import RunContext
from experiments.costs import METER, Cost
from experiments.elicitors.base import OracleElicitor
from experiments.elicitors.implicit import ImplicitElicitor
from experiments.elicitors.sequence import SequenceElicitor
from experiments.infogain import binary_entropy


def test_measure_counts_only_the_work_inside():
    METER.add_batch(5, 50, 40)
    with METER.measure() as outer:
        METER.add_batch(3, 30, 20)
        with METER.measure() as inner:
            METER.add_batch(2, 10, 8)
    assert (inner.passes, inner.batches, inner.padded_tokens, inner.tokens) == (2, 1, 10, 8)
    assert (outer.passes, outer.batches, outer.padded_tokens, outer.tokens) == (5, 2, 40, 28)
    assert outer.seconds >= inner.seconds >= 0
    assert Cost(1, 1, 2, 3) + Cost(1, 0, 1, 1) - Cost(1, 0, 1, 1) == Cost(1, 1, 2, 3)


class FakeModel:
    """Stands in for QAModel: counts each prompt as one pass of one token, like QAModel.forward would."""
    head = "yes_prob"

    def predict(self, prompts, batch_size=64):
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            METER.add_batch(len(batch), len(batch), len(batch))
        return torch.randn(len(prompts))

    def info_gain_from_logits(self, logits):
        return binary_entropy(torch.sigmoid(logits))


def fake_elicitor(cls, bank):
    elicitor = cls.__new__(cls)
    elicitor.name, elicitor.batch_size, elicitor.bank = cls.__name__, 64, bank
    elicitor.model, elicitor.predicts_answers = FakeModel(), True
    return elicitor


@pytest.mark.parametrize("cls, passes_per_step", [
    (ImplicitElicitor, lambda n, k: n),
    (SequenceElicitor, lambda n, k: k + n * (1 + 2 * k)),
])
def test_play_counts_match_closed_forms(cls, passes_per_step):
    bank = CountryBank.load()
    questions = bank.split()["test"]
    oracle = OracleElicitor()
    oracle.setup(bank, questions)
    game = play.Game(bank, fake_elicitor(cls, bank), oracle, trial_length=3)

    known = bank.known_questions(0, questions)
    targets, candidates = known[:2], known[2:14]
    steps = play.play_trial(game, play.model_ig, 0, candidates, targets, random.Random(0))

    # Choosing question i scores the n - i candidates left; every step also predicts the k targets
    n, k = len(candidates), len(targets)
    assert [step.select_passes for step in steps] == [passes_per_step(n - i, k) for i in range(3)] + [0]
    assert all(step.target_passes == k for step in steps)


def test_oracle_run_reports_costs(tmp_path):
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("play", overrides=["elicitor=oracle", "n_trials=3", "trial_length=4"])
    table = play.evaluate(RunContext(cfg, tmp_path, "cpu"))

    # The oracle uses no LLM, so every pass count is zero, but the columns are there
    assert set(play.COST_COLUMNS) <= set(table.columns)
    assert (table[[column for column in play.COST_COLUMNS if not column.endswith("_s")]] == 0).all().all()
    records = pd.read_json(tmp_path / "results.jsonl", lines=True)
    assert (records.select_s >= 0).all()
