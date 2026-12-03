import torch
from hydra import compose, initialize

from experiments.bank import CountryBank
from experiments.train import TASKS, Batch


def test_label_smoothing_leaves_val_targets_hard():
    # Smoothing is applied in the training step, so every task's val targets stay the true answers
    bank = CountryBank.load()
    split = bank.split(unit="group", seed=0, split_groups_over=40)
    for name in ["explicit", "sequence"]:
        with initialize(version_base=None, config_path="../conf"):
            cfg = compose("train", overrides=[f"task={name}", "task.label_smoothing=0.2", "task.n_val=50"])
        task = TASKS[name](cfg.task, bank, split, seed=0)
        assert task.label_smoothing == 0.2
        targets = task.batch(task.val_sets[""]).targets
        assert set(targets.tolist()) <= {0.0, 1.0}


def test_both_split_validates_each_setting_separately():
    # With countries and questions held out at once, every task has a val set per setting (A, B, C), each drawn
    # from that setting's countries and questions
    bank = CountryBank.load()
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("train", overrides=["split=both"])
    split, countries = bank.split(**cfg.split), bank.split_countries(**cfg.split)
    blocks = bank.eval_blocks("val", **cfg.split)
    for name in ["explicit", "implicit", "sequence"]:
        with initialize(version_base=None, config_path="../conf"):
            task_cfg = compose("train", overrides=[f"task={name}", "task.n_val=30"]).task
        task = TASKS[name](task_cfg, bank, split, 0, countries, blocks)
        assert list(task.val_sets) == ["A", "B", "C"]
        for block, examples in task.val_sets.items():
            block_countries, block_questions = blocks[block]
            assert len(examples) == 30
            assert all(example.country in block_countries and example.question in block_questions
                       for example in examples)


def test_validation_logs_each_block_and_their_mean():
    from experiments.train import validation_metrics

    class Task:   # two blocks whose logits give known losses
        val_sets = {"A": [0.0] * 4, "B": [2.0] * 2}

        def batch(self, examples):
            return Batch([""] * len(examples), torch.ones(len(examples)))

        def loss(self, model, logits, batch, reduction="mean"):
            return logits if reduction == "none" else logits.mean()

        def metrics(self, model, logits, batch):
            return {"accuracy": 1.0}

    class Model:
        def eval(self): pass
        def train(self): pass
        def __call__(self, prompts): return Model.values.pop(0)

    Model.values = [torch.zeros(4), torch.full((2,), 2.0)]
    metrics, example_losses = validation_metrics(Model(), Task(), batch_size=64)
    assert metrics == {"loss": 1.0, "loss_A": 0.0, "accuracy_A": 1.0, "loss_B": 2.0, "accuracy_B": 1.0}
    assert example_losses == {"A": [0.0] * 4, "B": [2.0] * 2}
