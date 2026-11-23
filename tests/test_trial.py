import pandas as pd
import torch
from hydra import compose, initialize

from experiments import run
from experiments.data.countries import SRC
from experiments.models import ElicitationModel
from experiments.models.base import make_tokenizer

ANSWERS = pd.read_csv(SRC / "answers.csv", index_col="iso3").drop(columns="name")
QUESTIONS = pd.read_csv(SRC / "questions.csv", index_col="id")["question"]


class Checker(ElicitationModel):
    """Checks that the ids and answers a model is given agree with the dataset, and with each other."""
    name = "checker"

    def __init__(self):
        self.tokenizer = make_tokenizer("gpt2")
        self.calls = 0

    def predict(self, t):
        self.calls += 1
        assert len(t.asked) == t.step + 1  # the env asks one random question before selection starts
        assert len(t.candidates) == t.designs.shape[0]
        text = self.tokenizer.decode(t.context[0])
        known = {ANSWERS.columns[qid]: {"Yes": 1, "No": 0}[a] for qid, a in t.asked}
        matches = (ANSWERS[list(known)] == pd.Series(known)).all(axis=1)
        assert matches.any(), "asked answers fit no country"
        for qid, answer in t.asked:
            assert f"{QUESTIONS.iloc[qid]}\n<Answer>{answer}" in text
        return torch.full((len(t.target_qids), len(t.answers)), 1 / len(t.answers))

    def eig(self, t):
        return torch.rand(len(t.candidates))


def test_trial_ids_match_tokens(tmp_path, monkeypatch):
    checker = Checker()
    monkeypatch.setattr(run, "instantiate", lambda *a, **k: checker)
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("config", overrides=["dataset=countries", "n_trials=5", "methods=[random,info_gain]"])
    run.evaluate(cfg, tmp_path, "cpu")
    assert checker.calls == 5 * 2 * cfg.trial_length
    assert (tmp_path / "metrics.csv").exists()
