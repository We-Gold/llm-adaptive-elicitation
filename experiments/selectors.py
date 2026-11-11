"""Question-selection policies. Each returns (index into the remaining candidates, per-candidate scores or None).

Names match the authors' --sampling_list so results files stay comparable.
"""
import torch

from eval.info_gain import MCTS, calc_info_gain


def random(s):
    return torch.randint(0, s.designs.shape[0], (1,)), None


def info_gain(s):
    scores = calc_info_gain(s.model, s.context, s.designs, s.targets, s.answer_token, s.answer_tokens)
    return torch.argmax(scores), scores


def mcts(s):
    scores = MCTS(s.model, s.env, s.context, s.designs, s.targets, s.answer_token, s.answer_tokens,
                  depth=s.trial_length - s.trial - 2)
    return torch.argmax(scores), scores


def similarity(s):
    return torch.argmax(s.embedder.similarity(s.designs, s.targets)), None


SELECTORS = {f.__name__: f for f in (random, info_gain, mcts, similarity)}
