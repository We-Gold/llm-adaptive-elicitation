import torch

from experiments.bank import CountryBank
from experiments.elicitors.base import Elicitor, History
from experiments.elicitors.qa_model import implicit_prompt, load_trained


class ImplicitElicitor(Elicitor):
    """The implicit model g(history, question): one forward pass per candidate. With the yes_prob head it also
    predicts target answers."""

    def __init__(self, name: str, run_dir: str, checkpoint="best", batch_size=64, device="cpu"):
        self.name, self.batch_size, self.bank = name, batch_size, None
        self.model = load_trained(run_dir, checkpoint, device).model
        self.predicts_answers = self.model.head == "yes_prob"

    def setup(self, bank: CountryBank, questions: list[int]) -> None:
        self.bank = bank

    def scores(self, history: History, candidates: list[int], targets: list[int]) -> torch.Tensor:
        return self.model.info_gain_from_logits(self._logits(history, candidates))

    def p_yes(self, history: History, questions: list[int]) -> torch.Tensor:
        return torch.sigmoid(self._logits(history, questions))

    def _logits(self, history: History, questions: list[int]) -> torch.Tensor:
        """Run the model on each question, asked after this history."""
        return self.model.predict(self._prompts(history, questions), self.batch_size)

    def _prompts(self, history: History, questions: list[int]) -> list[str]:
        """Write the prompt for each question, asked after this history."""
        history_text = [(self.bank.question_text(question), answer) for question, answer in history]
        return [implicit_prompt(history_text, self.bank.question_text(question)) for question in questions]
