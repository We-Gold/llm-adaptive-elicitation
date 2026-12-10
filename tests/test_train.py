import torch
from hydra import compose, initialize

from experiments.bank import CountryBank
from experiments.train import TASKS, Batch


ALL_SETTINGS = ["new_questions", "new_countries", "new_both"]


def build_task(bank, approach, format, *overrides, settings=("new_questions",)):
    """Build a task as training does, on the default split with every value it reads set here, and return it with
    its config."""

    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("train", overrides=[f"approach={approach}", f"approach.format={format}", "approach.lr=1e-4",
                                          "approach.label_smoothing=0", "approach.n_val=30", *overrides])

    split, countries = bank.split(**cfg.split), bank.split_countries(**cfg.split)

    return TASKS[(approach, format)](cfg.approach, bank, split, 0, countries,
                                     bank.eval_blocks("val", list(settings), **cfg.split)), cfg


def test_label_smoothing_leaves_val_targets_hard():
    # Check every task's val targets stay the true answers, since smoothing is applied in the training step
    bank = CountryBank.load()

    # Check an explicit and a sequence task, each with smoothing on
    for approach, format in [("explicit", "cells"), ("sequence", "single")]:
        task, _ = build_task(bank, approach, format, "approach.label_smoothing=0.2")
        assert task.label_smoothing == 0.2
        targets = task.batch(task.val_sets["new_questions"]).targets
        assert set(targets.tolist()) <= {0.0, 1.0}


def test_every_approach_validates_each_setting_separately():
    # Check every task has a val set per setting, each drawn from that setting's countries and questions
    bank = CountryBank.load()

    # Check every approach's val sets against its settings' blocks
    for approach, format in [("explicit", "cells"), ("implicit", "single"), ("sequence", "single")]:
        task, cfg = build_task(bank, approach, format, settings=ALL_SETTINGS)
        blocks = bank.eval_blocks("val", ALL_SETTINGS, **cfg.split)
        assert list(task.val_sets) == ALL_SETTINGS

        # Check each val set is drawn from its setting's countries and questions
        for block, examples in task.val_sets.items():
            block_countries, block_questions = blocks[block]
            assert len(examples) == 30
            assert all(example.country in block_countries and example.question in block_questions
                       for example in examples)


def test_micro_batch_splits_a_batch_only_where_the_backbone_needs_it():
    from omegaconf import OmegaConf

    from experiments.train import micro_batch

    llama8b = OmegaConf.create({"name": "llama8b", "micro_batch": {"transcript": 8}})
    assert micro_batch(llama8b, "transcript", 16) == 8
    assert micro_batch(llama8b, "cells", 16) == 16
    assert micro_batch(OmegaConf.create({"name": "gpt2"}), "transcript", 16) == 16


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

    # Validate with a model that returns each block's logits in turn
    Model.values = [torch.zeros(4), torch.full((2,), 2.0)]
    metrics, example_losses = validation_metrics(Model(), Task(), batch_size=64)

    assert metrics == {"loss": 1.0, "loss_A": 0.0, "accuracy_A": 1.0, "loss_B": 2.0, "accuracy_B": 1.0}
    assert example_losses == {"A": [0.0] * 4, "B": [2.0] * 2}
