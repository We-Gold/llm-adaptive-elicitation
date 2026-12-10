from abc import ABC, abstractmethod

import torch

from experiments.bank import CountryBank
from experiments.infogain import info_gain, log_posterior, predict_yes, target_info_gain

History = list[tuple[int, int]]   # [(question, answer 1 / 0)], questions as positions in the bank


class Elicitor(ABC):
    """A model the countries game can ask: it scores candidate questions, and may also predict answers and keep
    a posterior over countries. Subclasses declare those optional abilities with the two flags below."""

    predicts_answers: bool = False   # implements p_yes
    has_posterior: bool = False      # implements log_posterior
    setup_cost: dict | None = None   # one-time LLM work done in setup (explicit's table), with "cached" if reused

    def setup(self, bank: CountryBank, questions: list[int]) -> None:
        """Prepare for a game over these questions (every question that may be asked or targeted)."""

    @abstractmethod
    def scores(self, history: History, candidates: list[int], targets: list[int]) -> torch.Tensor:
        """Estimate the information gain of asking each candidate next.

        targets are the questions the game scores predictions on; an elicitor may aim its estimate at them
        (information about their answers) or ignore them (information about the hidden country).
        """

    def p_yes(self, history: History, questions: list[int]) -> torch.Tensor:
        """Predict P(yes | history) for each question. Only called when predicts_answers is set."""
        raise NotImplementedError(f"{type(self).__name__} doesn't predict answers")

    def log_posterior(self, history: History) -> torch.Tensor:
        """Compute log P(country | history) over all countries. Only called when has_posterior is set."""
        raise NotImplementedError(f"{type(self).__name__} has no posterior")


class MatrixElicitor(Elicitor):
    """Exact Bayes (Eqs. 3-4) over a fixed matrix of P(yes | country, question), which subclasses set."""

    predicts_answers = True
    has_posterior = True

    def __init__(self):
        """Start without a matrix; subclasses set one in setup."""
        self.p_yes_matrix = None

    def set_matrix(self, p_yes_matrix: torch.Tensor) -> None:
        """Use this matrix for every later question."""
        self.p_yes_matrix = p_yes_matrix

    def log_posterior(self, history: History) -> torch.Tensor:
        """Compute log P(country | history) by exact Bayes over the matrix."""
        return log_posterior(self.p_yes_matrix, history)

    def scores(self, history: History, candidates: list[int], targets: list[int]) -> torch.Tensor:
        """Compute each candidate's exact information gain about the country, ignoring the targets."""
        return info_gain(self.log_posterior(history).exp(), self.p_yes_matrix[:, candidates])

    def p_yes(self, history: History, questions: list[int]) -> torch.Tensor:
        """Predict P(yes | history) for each question by averaging the matrix over the posterior."""
        return predict_yes(self.log_posterior(history).exp(), self.p_yes_matrix[:, questions])


class ExactElicitor(MatrixElicitor):
    """An elicitor that knows every country's answers (not which country is hidden): exact Bayes over the dataset, the
    reference."""

    def setup(self, bank: CountryBank, questions: list[int]) -> None:
        """Use the dataset's own answers as the matrix."""
        self.set_matrix(bank.answers)


class TargetDirected:
    """Mixed into a MatrixElicitor: choose questions by the sequence elicitor's target-directed rule (the expected
    drop in the target predictions' entropy, exactly over the matrix) instead of information about the country."""

    def scores(self, history: History, candidates: list[int], targets: list[int]) -> torch.Tensor:
        """Compute each candidate's expected drop in the targets' entropy, exactly over the matrix."""
        return target_info_gain(self.log_posterior(history).exp(), self.p_yes_matrix[:, candidates],
                                self.p_yes_matrix[:, targets])


class TargetExactElicitor(TargetDirected, ExactElicitor):
    """Exact Bayes with the target-directed rule. A perfect model, so the rule has no model errors to
    exploit: tests whether the rule itself helps predict the targets."""
