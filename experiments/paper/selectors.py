from dataclasses import dataclass
from typing import Protocol

import torch

from eval.info_gain import MCTS, QuestionEmbedder
from experiments.paper.env import QidEnv
from experiments.paper.models import ElicitationModel, PaperModel, Trial


@dataclass
class PaperSelection:
    """What a selector may look at when choosing the next question."""
    model: ElicitationModel
    trial: Trial
    env: QidEnv
    embedder: QuestionEmbedder | None   # only set for method similarity


class PaperSelector(Protocol):
    def __call__(self, selection: PaperSelection) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Choose the next question: its index into trial.designs, and every candidate's score (or None)."""


def require_language_model(model: ElicitationModel, method: str) -> None:
    """Raise a TypeError when a method that simulates answers is given a model that can't."""

    # Reject models that can't simulate answers
    if not isinstance(model, PaperModel):
        raise TypeError(f"method {method} simulates answers with a language model; {model.name} isn't one")


def random(selection: PaperSelection) -> tuple[torch.Tensor, None]:
    """Choose a candidate uniformly at random."""
    return torch.randint(0, selection.trial.designs.shape[0], (1,)), None


def info_gain(selection: PaperSelection) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose the candidate with the highest expected information gain under the model, and return it with the
    scores."""

    scores = selection.model.eig(selection.trial)

    return torch.argmax(scores), scores


def mcts(selection: PaperSelection) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose a candidate by Monte Carlo tree search over simulated answers, and return it with the scores."""

    require_language_model(selection.model, "mcts")
    trial = selection.trial

    # Search the remaining steps of the trial
    scores = MCTS(selection.model.llm, selection.env, trial.context, trial.designs, trial.targets,
                  trial.answer_token, trial.answer_tokens, depth=trial.trial_length - trial.step - 2)

    return torch.argmax(scores), scores


def similarity(selection: PaperSelection) -> tuple[torch.Tensor, None]:
    """Choose the candidate most similar to the targets (the ICT baseline's rule)."""
    return torch.argmax(selection.embedder.similarity(selection.trial.designs, selection.trial.targets)), None


# Name methods as in the replication results, so their results files stay comparable
SELECTORS: dict[str, PaperSelector] = {f.__name__: f for f in (random, info_gain, mcts, similarity)}
