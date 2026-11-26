from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.tracking import RunLog

RUN_CONFIG = "config.yaml"


@dataclass
class RunContext:
    """Where an entry point runs: its config, run folder, device, and log (None outside a logged run)."""
    cfg: DictConfig
    run_dir: Path
    device: str
    log: RunLog | None = None


class ExperimentBody(Protocol):
    """The work an entry point does inside run_experiment."""

    def __call__(self, run: RunContext) -> pd.DataFrame | None:
        """Do the experiment, returning a metrics table to plot in W&B, or None."""


def pick_device(device: str) -> str:
    """Return the configured device, or with "auto" the best available one: cuda, then mps, then cpu."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_run_config(cfg: DictConfig, run_dir: Path) -> None:
    """Write the resolved config to the run folder the first time, so resumes and evals rebuild the same run."""
    path = Path(run_dir) / RUN_CONFIG
    if not path.exists():
        OmegaConf.save(cfg, path, resolve=True)


def load_run_config(run_dir: str | Path) -> DictConfig:
    """Load the config a run was started with, falling back to Hydra's copy for runs from before config.yaml."""
    run_dir = Path(run_dir)
    path = run_dir / RUN_CONFIG
    return OmegaConf.load(path if path.exists() else run_dir / ".hydra" / "config.yaml")


def run_experiment(cfg: DictConfig, kind: str, fields: dict, tags: list[str], body: ExperimentBody,
                   step_col="n_selected") -> None:
    """Run body in this Hydra run's folder, saving its config and logging whether it succeeded. step_col is the
    table's x axis in W&B."""
    # Locate the run folder and pick the device
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    device = pick_device(cfg.device)
    print(OmegaConf.to_yaml(cfg), f"device: {device}", sep="")

    # Keep the config next to the results
    save_run_config(cfg, run_dir)

    # Run the body, recording success or failure either way
    log = RunLog(cfg, run_dir, device, fields, tags=[kind, *tags], kind=kind)
    try:
        table = body(RunContext(cfg, run_dir, device, log))
    except BaseException as error:
        log.finish(error=error)
        raise
    log.finish(table, step_col=step_col)
