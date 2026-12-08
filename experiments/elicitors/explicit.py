import hashlib
import json
from pathlib import Path

import torch

from experiments.bank import CountryBank
from experiments.checkpoint import checkpoint_dir
from experiments.costs import METER
from experiments.elicitors.base import MatrixElicitor, TargetDirected
from experiments.elicitors.qa_model import explicit_prompt, load_trained

# Hex digits of the hash naming a cached matrix: plenty to tell question sets apart
CACHE_KEY_LENGTH = 10


def table_path(run_dir: str, checkpoint: str, questions: list[int]) -> Path:
    """Where a checkpoint's predicted country x question table for these questions is cached."""
    key = hashlib.sha1(str(sorted(questions)).encode()).hexdigest()[:CACHE_KEY_LENGTH]
    return checkpoint_dir(run_dir, checkpoint) / f"p_yes_{key}.pt"


class ExplicitElicitor(MatrixElicitor):
    """The explicit model f(country, question): predicts the whole country x question matrix once, then runs
    exact Bayes over it. The matrix is cached in the checkpoint folder, keyed by the game's questions, with what
    it cost to predict next to it, so a run that reuses it still reports that cost."""

    def __init__(self, run_dir: str, checkpoint="best", batch_size=64, device="cpu"):
        super().__init__()
        self.run_dir, self.checkpoint, self.batch_size, self.device = run_dir, checkpoint, batch_size, device

    def setup(self, bank: CountryBank, questions: list[int]) -> None:
        """Predict (or load from the cache) P(yes) for every country and game question."""
        # Reuse the predicted matrix if this checkpoint already scored these questions
        cache = table_path(self.run_dir, self.checkpoint, questions)
        cost_file = cache.with_suffix(".cost.json")
        if cache.exists():
            predicted = torch.load(cache)
            cost = json.loads(cost_file.read_text()) if cost_file.exists() else {}
            self.setup_cost = {**cost, "cached": True}
        else:
            # Predict it, timing the model load too, and save its cost with it
            with METER.measure() as cost:
                predicted = self._predict(bank, questions)
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(predicted, cache)
            cost_file.write_text(json.dumps(cost.as_dict()))
            self.setup_cost = {**cost.as_dict(), "cached": False}

        # Fill the game's columns of the matrix, leaving other questions unknown
        p_yes_matrix = torch.full_like(bank.answers, float("nan"))
        p_yes_matrix[:, questions] = predicted
        self.set_matrix(p_yes_matrix)

    def _predict(self, bank: CountryBank, questions: list[int]) -> torch.Tensor:
        """Ask the model P(yes) for every country and question, as a [n_countries, len(questions)] matrix."""
        model = load_trained(self.run_dir, self.checkpoint, self.device).model
        prompts = [explicit_prompt(bank.country_name(country), bank.question_text(question))
                   for country in range(bank.n_countries) for question in questions]
        logits = model.predict(prompts, self.batch_size)
        return torch.sigmoid(logits).double().view(bank.n_countries, len(questions))


class ExplicitTargetElicitor(TargetDirected, ExplicitElicitor):
    """The explicit model's table and exact Bayes, choosing questions by the sequence elicitor's target-directed
    rule: the explicit model under the other approach's selection rule."""
