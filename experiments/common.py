import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from experiments import decisions   # registers the ${decision:...} resolver every config may use
from experiments.paths import PROGRESS_FILE, RUN_CONFIG  # noqa: F401 (also imported from here)
from experiments.tracking import RunLog

PROGRESS_INTERVAL_S = 30   # how often the bar is printed and progress.json written, so Slurm logs stay short


@dataclass
class RunContext:
    """Where an entry point runs: its config, run folder, device, and log (None outside a logged run)."""

    cfg: DictConfig
    run_dir: Path
    device: str
    log: RunLog | None = None


class Progress(tqdm):
    """A progress bar that also writes the run's progress.json, which `make jobs` reads to estimate time left:
    units done and in all, and when this process started counting (done_at_start is above 0 after a resume)."""

    def __init__(self, run_dir: Path, total: int, initial=0, desc=None):
        """Start the bar at initial of total units, and write the first progress.json."""

        super().__init__(total=total, initial=initial, desc=desc, mininterval=PROGRESS_INTERVAL_S)
        self.path, self.started, self.done_at_start, self.saved = Path(run_dir) / PROGRESS_FILE, time.time(), initial, 0

        self.save()

    def update(self, n=1):
        """Count n more units done, and rewrite progress.json every PROGRESS_INTERVAL_S and at the end."""

        super().update(n)

        # Rewrite progress.json at most every interval, and once at the end
        if time.time() - self.saved >= PROGRESS_INTERVAL_S or self.n >= self.total:
            self.save()

    def save(self) -> None:
        """Write the units done, the total, and the timing to progress.json."""

        self.saved = time.time()
        self.path.write_text(json.dumps({"done": self.n, "total": self.total, "done_at_start": self.done_at_start,
                                         "started": self.started, "updated": self.saved}))


def progress_range(run_dir: Path, total: int):
    """Yield range(total), with a Progress bar counting each finished item."""

    progress = Progress(run_dir, total)

    # Hand out each item, and count it once the caller finishes it
    for item in range(total):
        yield item
        progress.update()

    progress.close()


class ExperimentBody(Protocol):
    """The work an entry point does inside run_experiment."""

    def __call__(self, run: RunContext) -> pd.DataFrame | None:
        """Do the experiment, returning a metrics table to plot in W&B, or None."""


def pick_device(device: str) -> str:
    """Return the configured device, or with "auto" the best available one: cuda, then mps, then cpu."""

    # Use the configured device unless it is auto
    if device != "auto":
        return device

    # Prefer a CUDA GPU when there is one
    if torch.cuda.is_available():
        return "cuda:0"

    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_run_config(cfg: DictConfig, run_dir: Path) -> None:
    """Write the resolved config to the run folder the first time, so resumes and evals rebuild the same run."""

    path = Path(run_dir) / RUN_CONFIG

    # Write the config only once, so a resume keeps the original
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

    # Keep the config next to the results, and record the decisions it read from other experiments
    OmegaConf.to_container(cfg, resolve=True)
    save_run_config(cfg, run_dir)
    fields = {**fields, "decisions": dict(decisions.USED)}

    # Run the body, recording success or failure either way
    log = RunLog(cfg, run_dir, device, fields, tags=[kind, *tags], kind=kind)

    try:
        table = body(RunContext(cfg, run_dir, device, log))
    except BaseException as error:
        log.finish(error=error)
        raise

    log.finish(table, step_col=step_col)
