from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from eval.active_qa_env import ActiveEnv


class EntityDraw(NamedTuple):
    """One entity's sampled targets and candidates (token sequences), with their question ids."""
    targets: list[torch.Tensor]
    designs: list[torch.Tensor]
    target_qids: list[int]
    design_qids: list[int]


class QidEnv(ActiveEnv):
    """ActiveEnv for entities that answer only some questions, whose ids are listed in data_dict["qids"][split].

    ActiveEnv treats a question's position in the entity as its id, which only holds when every entity answers
    every question in the same order. Without "qids" this draws the same random numbers as ActiveEnv, so seeded
    runs match the replication runs.
    """

    def __init__(self, dataset, num_targets: int, num_designs: int, split: str, proportion: float | None = None):
        super().__init__(dataset, num_targets, num_designs, split, proportion=proportion)
        self.qids = dataset.data_dict.get("qids", {}).get(split)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Draw a trial and ask its first question, and return (context, designs, targets, mean target answer share)."""

        # Redraw until an entity has enough questions and, with a proportion set, its targets are rare enough
        while True:
            draw = self._draw_entity()

            # Redraw when the entity has too few questions
            if draw is None:
                continue

            # Accept any entity when no proportion is set
            if self.proportion is None:
                avg_prob = 0
                break

            avg_prob = self._mean_answer_share(draw)

            # Accept the entity once its targets are rare enough
            if avg_prob < self.proportion:
                break

        # Store the trial's padded targets and candidates
        self.target_idx, self.design_idx = draw.target_qids, draw.design_qids
        self.targets = pad_sequence(draw.targets, batch_first=True, padding_value=self.pad_token)
        self.designs = pad_sequence(draw.designs, batch_first=True, padding_value=self.pad_token)

        # Ask one random candidate first, so every method starts from the same one-answer context
        first = torch.randint(0, len(draw.designs), (1,))
        self.designs, context, self.design_idx, self.first_qid = self.get_chosen_context(
            self.designs, first, self.design_idx)

        return context, self.designs, self.targets, avg_prob

    def _draw_entity(self) -> EntityDraw | None:
        """Sample a random entity's targets and candidates, or return None if it has too few questions."""

        entity = torch.randint(0, len(self.data), (1,))

        # Reject entities with too few questions for a trial
        if len(self.data[entity]) <= self.num_targets + self.num_designs + 1:
            return None

        # Shuffle the entity's Q/A pairs, then take targets and candidates from the front
        self.curr_entity = [torch.tensor(seq, dtype=torch.int64) for seq in self.data[entity]]
        ids = self.qids[entity] if self.qids is not None else list(range(len(self.curr_entity)))
        order = torch.randperm(len(self.curr_entity)).tolist()
        target_pos = order[:self.num_targets]
        design_pos = order[self.num_targets:self.num_targets + self.num_designs + 1]

        return EntityDraw([self.curr_entity[i] for i in target_pos], [self.curr_entity[i] for i in design_pos],
                          [ids[i] for i in target_pos], [ids[i] for i in design_pos])

    def _mean_answer_share(self, draw: EntityDraw) -> float:
        """Average how common each target's true answer is across entities (low means a hard trial)."""

        total = 0

        # Add up how common each target's answer is
        for target, qid in zip(draw.targets, draw.target_qids):
            # Read the target's true answer and add how common it is
            answer = target[torch.where(target == self.answer_token)[0] + 1]
            total += self.proportion_dict[qid][answer.item()]

        return total / len(draw.targets)
