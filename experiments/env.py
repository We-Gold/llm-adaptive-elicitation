import torch
from torch.nn.utils.rnn import pad_sequence

from eval.active_qa_env import ActiveEnv


class QidEnv(ActiveEnv):
    """ActiveEnv where an entity's questions can be a subset, listed in data_dict["qids"][split].

    Upstream treats a question's position in the entity as its id, which only holds when every entity
    answers every question in the same order. Without "qids" this behaves exactly like upstream,
    drawing the same random numbers, so seeded runs match run_eval.py.
    """

    def __init__(self, dataset, num_targets, num_designs, split, proportion=None):
        super().__init__(dataset, num_targets, num_designs, split, proportion=proportion)
        self.qids = dataset.data_dict.get("qids", {}).get(split)

    def reset(self):
        while True:
            idx = torch.randint(0, len(self.data), (1,))
            avg_prob = 0
            if len(self.data[idx]) > self.num_targets + self.num_designs + 1:
                self.curr_entity = [torch.tensor(seq, dtype=torch.int64) for seq in self.data[idx]]
                ids = self.qids[idx] if self.qids is not None else list(range(len(self.curr_entity)))
                random_idx = torch.randperm(len(self.curr_entity)).tolist()
                target_pos = random_idx[:self.num_targets]
                design_pos = random_idx[self.num_targets:self.num_targets + self.num_designs + 1]
                targets = [self.curr_entity[i] for i in target_pos]
                designs = [self.curr_entity[i] for i in design_pos]
                target_idx, design_idx = [ids[i] for i in target_pos], [ids[i] for i in design_pos]
                if self.proportion is None:
                    break
                for target, qid in zip(targets, target_idx):
                    answer = target[torch.where(target == self.answer_token)[0] + 1]
                    avg_prob += self.proportion_dict[qid][answer.item()]
                avg_prob /= len(targets)
                if avg_prob < self.proportion:
                    break
        self.target_idx = target_idx
        self.design_idx = design_idx
        self.targets = pad_sequence(targets, batch_first=True, padding_value=self.pad_token)
        self.designs = pad_sequence(designs, batch_first=True, padding_value=self.pad_token)

        randn = torch.randint(0, len(designs), (1,))
        self.designs, context, self.design_idx, self.first_qid = self.get_chosen_context(
            self.designs, randn, self.design_idx)
        return context, self.designs, self.targets, avg_prob
