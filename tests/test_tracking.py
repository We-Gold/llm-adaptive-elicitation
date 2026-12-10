import pandas as pd
import wandb
from omegaconf import OmegaConf

from experiments.tracking import RunLog, wandb_available


def test_offline_mode_alone_does_not_turn_on_wandb(monkeypatch, tmp_path):
    # Set WANDB_MODE=offline as Slurm jobs do, for a user who never logged in, who should get local logs only
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NETRC", str(tmp_path / "missing"))

    assert not wandb_available(OmegaConf.create({"enabled": True}))


def test_game_table_uploads_to_wandb(monkeypatch, tmp_path):
    # Start an offline run (no key, no network)
    monkeypatch.setenv("WANDB_MODE", "offline")
    log = RunLog.__new__(RunLog)
    log.run_dir = tmp_path
    log.wandb = wandb.init(project="test", dir=str(tmp_path))

    # Upload a table shaped like play's metrics.csv
    table = pd.DataFrame({"chooser": ["random", "model"] * 2, "n_selected": [0, 0, 1, 1], "n_trials": [2] * 4,
                          "accuracy": [0.5, 0.5, 0.6, 0.7]})
    (tmp_path / "metrics.csv").write_text(table.to_csv(index=False))
    log._log_table(table, step_col="n_selected")
    log.wandb.finish()


def test_context_table_uploads_to_wandb(monkeypatch, tmp_path):
    # Start an offline run (no key, no network)
    monkeypatch.setenv("WANDB_MODE", "offline")
    log = RunLog.__new__(RunLog)
    log.run_dir = tmp_path
    log.wandb = wandb.init(project="test", dir=str(tmp_path))

    # Upload a context table, which has no chooser and so logs one series per metric
    table = pd.DataFrame({"n_context": [0, 2], "n_trials": [2, 2], "ig_ratio": [0.7, 0.8]})
    (tmp_path / "metrics.csv").write_text(table.to_csv(index=False))
    log._log_table(table, step_col="n_context")
    log.wandb.finish()
