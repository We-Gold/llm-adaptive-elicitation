"""Question-selection policies: (model, trial, env, embedder) -> (index into t.designs, per-candidate scores or None).

Names match the authors' --sampling_list so results files stay comparable.
"""
import torch

from eval.info_gain import MCTS
from experiments.models import PaperModel


def needs_llm(model, method):
    if not isinstance(model, PaperModel):
        raise TypeError(f"method {method} simulates answers with a language model; {model.name} isn't one")


def random(model, t, env, embedder):
    return torch.randint(0, t.designs.shape[0], (1,)), None


def info_gain(model, t, env, embedder):
    scores = model.eig(t)
    return torch.argmax(scores), scores


def mcts(model, t, env, embedder):
    needs_llm(model, "mcts")
    scores = MCTS(model.llm, env, t.context, t.designs, t.targets, t.answer_token, t.answer_tokens,
                  depth=t.trial_length - t.step - 2)
    return torch.argmax(scores), scores


def similarity(model, t, env, embedder):
    return torch.argmax(embedder.similarity(t.designs, t.targets)), None


SELECTORS = {f.__name__: f for f in (random, info_gain, mcts, similarity)}
