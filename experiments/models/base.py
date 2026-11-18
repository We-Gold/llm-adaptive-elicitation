"""The interface every model implements. run.py and the selectors only talk to ElicitationModel."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

SPECIAL_TOKENS = ["<EOS>", "<EOP>", "[PAD]", "<Answer>"]


@dataclass
class Trial:
    """What a model sees at one step of a trial: everything known so far about the hidden entity.

    Tokens and question ids describe the same questions, so a model can use whichever it needs.
    designs and targets include their answers (the env stores Q/A pairs), so a model must not read
    the answers out of them.
    """
    context: torch.Tensor       # [1, L] tokens of the Q/A pairs asked so far
    designs: torch.Tensor       # [n_candidates, L] candidate Q/A pairs, padded
    targets: torch.Tensor       # [n_targets, L] target Q/A pairs, padded
    asked: list                 # [(qid, answer string)] in the order asked
    candidates: list            # qids of designs, same order
    target_qids: list           # qids of targets, same order
    answers: list               # the dataset's answer options; predict() returns probabilities in this order
    answer_token: int           # id of the <Answer> token
    answer_tokens: torch.Tensor # token id of each answer option
    dataset: object             # dataset.common.TextDataClass, for text lookups
    step: int                   # questions chosen so far (0 at the start)
    trial_length: int


class ElicitationModel(ABC):
    name: str
    tokenizer: object  # builds the environment's token tensors, even for a model that ignores them

    @abstractmethod
    def predict(self, t: Trial) -> torch.Tensor:
        """[n_targets, n_answers] probabilities over t.answers for each target question."""

    def eig(self, t: Trial) -> torch.Tensor:
        """[n_candidates] score per candidate question, higher is asked first (method info_gain)."""
        raise NotImplementedError(f"{type(self).__name__} has no eig(); it can't run method info_gain")


def make_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tokenizer


def answer_tokens(tokenizer, answers):
    # the token right after <Answer>, as in active_qa.py
    return torch.tensor([tokenizer(f"<Answer>{a}")["input_ids"][-1] for a in answers])


def pick_device(device):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"
