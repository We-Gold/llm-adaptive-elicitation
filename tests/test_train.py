from hydra import compose, initialize

from experiments.bank import CountryBank
from experiments.train import TASKS


def test_label_smoothing_leaves_val_targets_hard():
    # Smoothing is applied in the training step, so every task's val targets stay the true answers
    bank = CountryBank.load()
    split = bank.split(unit="group", seed=0, split_groups_over=40)
    for name in ["explicit", "sequence"]:
        with initialize(version_base=None, config_path="../conf"):
            cfg = compose("train", overrides=[f"task={name}", "task.label_smoothing=0.2", "task.n_val=50"])
        task = TASKS[name](cfg.task, bank, split, seed=0)
        assert task.label_smoothing == 0.2
        targets = task.batch(task.val_examples).targets
        assert set(targets.tolist()) <= {0.0, 1.0}
