from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

SPECIAL_TOKENS = ["<EOS>", "<EOP>", "[PAD]", "<Answer>"]


@dataclass
class Trial:
    """What a model sees at one step of a trial: everything known so far about the hidden entity.

    Tokens and question ids describe the same questions, so a model can use whichever it needs. designs and
    targets include their answers (the environment stores Q/A pairs), so a model must not read answers from them.
    """
    context: torch.Tensor        # [1, L] tokens of the Q/A pairs asked so far
    designs: torch.Tensor        # [n_candidates, L] candidate Q/A pairs, padded
    targets: torch.Tensor        # [n_targets, L] target Q/A pairs, padded
    asked: list                  # [(qid, answer string)] in the order asked
    candidates: list             # qids of designs, same order
    target_qids: list            # qids of targets, same order
    answers: list                # the dataset's answer options; predict() returns probabilities in this order
    answer_token: int            # id of the <Answer> token
    answer_tokens: torch.Tensor  # token id of each answer option
    dataset: object              # dataset.common.TextDataClass, for text lookups
    step: int                    # questions chosen so far (0 at the start)
    trial_length: int


class ElicitationModel(ABC):
    """A model for the trial-based eval (experiments/paper/run.py); run.py and the selectors only use this interface."""

    name: str
    tokenizer: object  # builds the environment's token tensors, even for a model that ignores them

    @abstractmethod
    def predict(self, trial: Trial) -> torch.Tensor:
        """Return [n_targets, n_answers] probabilities over trial.answers for each target question."""

    def eig(self, trial: Trial) -> torch.Tensor:
        """Return a [n_candidates] score per candidate question; method info_gain asks the highest."""
        raise NotImplementedError(f"{type(self).__name__} has no eig(); it can't run method info_gain")


def make_tokenizer(name: str):
    """Load the model's tokenizer, add the <Answer>, <EOS>, ... tokens that mark up the Q/A text, and return it."""

    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    return tokenizer


def answer_tokens(tokenizer, answers: list[str]) -> torch.Tensor:
    """Look up each answer option's token id: the token that follows <Answer> when the answer is tokenized after it."""
    return torch.tensor([tokenizer(f"<Answer>{answer}")["input_ids"][-1] for answer in answers])
