import torch

from experiments.elicitors.base import History
from experiments.elicitors.implicit import ImplicitElicitor
from experiments.infogain import binary_entropy

ANSWERS = (1, 0)   # the two answers simulated for each candidate: yes, no


class SequenceElicitor(ImplicitElicitor):
    """A model of P(answer | history, question) that chooses questions by target-directed expected information
    gain: how much the candidate's answer is expected to reduce the entropy of the target predictions.

    Each step costs one forward pass per target, per candidate and per target under each simulated answer:
    n_targets + n_candidates * (1 + 2 * n_targets) prompts.
    """

    def __init__(self, name: str, run_dir: str, checkpoint="best", batch_size=64, device="cpu"):
        super().__init__(name, run_dir, checkpoint, batch_size, device)
        if self.model.head != "yes_prob":
            raise ValueError(f"the sequence elicitor needs a yes_prob model, not {self.model.head!r}")

    def scores(self, history: History, candidates: list[int], targets: list[int]) -> torch.Tensor:
        # Write every prompt for the step, so one batched pass scores them all
        prompts = self._prompts(history, targets) + self._prompts(history, candidates)
        for candidate in candidates:
            for answer in ANSWERS:
                prompts += self._prompts(history + [(candidate, answer)], targets)
        p_yes = torch.sigmoid(self.model.predict(prompts, self.batch_size))

        # Split the predictions back into the target entropies now and after each simulated answer
        n_targets, n_candidates = len(targets), len(candidates)
        entropy_now = binary_entropy(p_yes[:n_targets]).mean()
        candidate_p_yes = p_yes[n_targets:n_targets + n_candidates]
        entropy_after = binary_entropy(p_yes[n_targets + n_candidates:]).view(n_candidates, len(ANSWERS), n_targets)

        # Average the entropy left after each answer, weighted by how likely the model thinks that answer is
        answer_probs = torch.stack([candidate_p_yes, 1 - candidate_p_yes], 1)
        expected_after = (answer_probs * entropy_after.mean(2)).sum(1)
        return entropy_now - expected_after
