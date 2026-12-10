import random

import pandas as pd
import pytest
import torch
from hydra import compose, initialize

from experiments import play
from experiments.bank import CountryBank
from experiments.common import RunContext
from experiments.costs import METER, Cost
from experiments.elicitors.base import ExactElicitor
from experiments.elicitors.implicit import ImplicitElicitor
from experiments.elicitors.sequence import SequenceElicitor
from experiments.infogain import binary_entropy


def test_measure_counts_only_the_work_inside():
    # Record work outside, inside the outer measure, and inside the inner one
    METER.add_batch(5, 50, 40)

    with METER.measure() as outer:
        METER.add_batch(3, 30, 20)

        with METER.measure() as inner:
            METER.add_batch(2, 10, 8)

    # Check each measure counts only its own work, and costs add and subtract
    assert (inner.passes, inner.batches, inner.padded_tokens, inner.tokens) == (2, 1, 10, 8)
    assert (outer.passes, outer.batches, outer.padded_tokens, outer.tokens) == (5, 2, 40, 28)
    assert outer.seconds >= inner.seconds >= 0
    assert Cost(1, 1, 2, 3) + Cost(1, 0, 1, 1) - Cost(1, 0, 1, 1) == Cost(1, 1, 2, 3)


class FakeModel:
    """A stand-in for QAModel that counts each prompt as one pass of one token, like QAModel.forward would."""

    def predict(self, prompts, batch_size=64):
        """Count each batch of prompts on the meter, and return random logits."""

        # Record one pass per prompt, batch by batch
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            METER.add_batch(len(batch), len(batch), len(batch))

        return torch.randn(len(prompts))

    def info_gain_from_logits(self, logits):
        """Return the answer entropy of each logit."""
        return binary_entropy(torch.sigmoid(logits))


def fake_elicitor(cls, bank):
    """Build an elicitor of this class around a FakeModel, without loading an LLM."""

    elicitor = cls.__new__(cls)
    elicitor.batch_size, elicitor.bank = 64, bank
    elicitor.model, elicitor.predicts_answers = FakeModel(), True

    return elicitor


@pytest.mark.parametrize("cls, passes_per_step", [
    (ImplicitElicitor, lambda n, k: n),
    (SequenceElicitor, lambda n, k: k + n * (1 + 2 * k)),
])
def test_play_counts_match_closed_forms(cls, passes_per_step):
    # Set up a game against the exact reference
    bank = CountryBank.load()
    questions = bank.split()["test"]
    exact = ExactElicitor()
    exact.setup(bank, questions)
    game = play.Game(bank, fake_elicitor(cls, bank), exact, trial_length=3)

    # Play one trial on the first country
    known = bank.known_questions(0, questions)
    targets, candidates = known[:2], known[2:14]
    steps = play.play_trial(game, play.model_choice, 0, candidates, targets, random.Random(0))

    # Choosing question i scores the n - i candidates left; every step also predicts the k targets
    n, k = len(candidates), len(targets)
    assert [step.select_passes for step in steps] == [passes_per_step(n - i, k) for i in range(3)] + [0]
    assert all(step.target_passes == k for step in steps)


def test_exact_run_reports_costs(tmp_path):
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("play", overrides=["n_trials=3", "trial_length=4"])

    table = play.evaluate(RunContext(cfg, tmp_path, "cpu"))

    # Check the exact reference reports every cost column, with zero passes since it uses no LLM
    assert set(play.COST_COLUMNS) <= set(table.columns)
    assert (table[[column for column in play.COST_COLUMNS if not column.endswith("_s")]] == 0).all().all()
    records = pd.read_json(tmp_path / "results.jsonl", lines=True)
    assert (records.select_s >= 0).all()
