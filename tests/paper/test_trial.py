import torch
from hydra import compose, initialize

from experiments.paper import run
from experiments.bank import CountryBank
from experiments.common import RunContext
from experiments.paper.models import ElicitationModel
from experiments.paper.models.base import make_tokenizer

BANK = CountryBank.load()


class Checker(ElicitationModel):
    """A model that checks that the ids and answers it is given agree with the dataset, and with each other."""

    name = "checker"

    def __init__(self):
        self.tokenizer = make_tokenizer("gpt2")
        self.calls = 0

    def predict(self, trial):
        """Check the trial agrees with the dataset, and return uniform probabilities."""

        self.calls += 1

        # Check the environment asked one random question before selection started
        assert len(trial.asked) == trial.step + 1
        assert len(trial.candidates) == trial.designs.shape[0]

        # Check some country gives every answer asked so far
        known = {qid: {"Yes": 1, "No": 0}[answer] for qid, answer in trial.asked}
        matches = torch.ones(BANK.n_countries, dtype=torch.bool)

        # Narrow the countries to those that fit each asked answer
        for qid, answer in known.items():
            matches &= BANK.answers[:, qid] == answer

        assert matches.any(), "asked answers fit no country"

        # Check the token context spells out the same questions and answers
        text = self.tokenizer.decode(trial.context[0])

        # Check each asked pair appears in the context
        for qid, answer in trial.asked:
            assert f"{BANK.question_text(qid)}\n<Answer>{answer}" in text

        return torch.full((len(trial.target_qids), len(trial.answers)), 1 / len(trial.answers))

    def eig(self, trial):
        """Return a random score per candidate."""
        return torch.rand(len(trial.candidates))


def test_trial_ids_match_tokens(tmp_path, monkeypatch):
    # Load the checker in place of the configured model
    checker = Checker()
    monkeypatch.setattr(run, "instantiate", lambda *args, **kwargs: checker)

    with initialize(version_base=None, config_path="../../conf/paper"):
        cfg = compose("eval", overrides=["dataset=countries", "n_trials=5", "methods=[random,info_gain]"])

    run.evaluate(RunContext(cfg, tmp_path, "cpu"))

    # Check every method predicted at every step of every trial
    assert checker.calls == 5 * 2 * cfg.trial_length
    assert (tmp_path / "metrics.csv").exists()
