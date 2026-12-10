import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.paths import ROOT

UPLOADED_FILES = ("config.yaml", "run_info.json", "metrics.csv", "metrics.jsonl", "results.json", "results.jsonl")


class GitState(NamedTuple):
    """The code version a run used: its git commit and whether it had uncommitted changes."""

    commit: str | None
    dirty: bool | None   # uncommitted changes when the run started


def group_column(table: pd.DataFrame) -> str | None:
    """Return the column a results table is split by: play's chooser, the paper eval's method, or None (context)."""
    return next((column for column in ("chooser", "method") if column in table), None)


def git_commit() -> GitState:
    """Identify the code being run, and return its commit and whether it is dirty. Compute nodes have no git: there
    it reads GIT_COMMIT ("<commit>:dirty" or "<commit>:clean"), which the pipeline sets when submitting the job."""

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)

        return GitState(commit.stdout.strip(), bool(status.stdout.strip()))
    except (OSError, subprocess.CalledProcessError):
        # Fall back to the commit the pipeline passed in
        if os.environ.get("GIT_COMMIT"):
            commit, state = os.environ["GIT_COMMIT"].split(":")
            return GitState(commit, state == "dirty")

        return GitState(None, None)


def wandb_available(wandb_cfg: DictConfig) -> bool:
    """Check whether W&B is enabled and this user has logged in; without a key, runs only log locally.

    WANDB_MODE=offline (set for Slurm jobs) only changes where a logged-in user's runs go, not whether W&B is used.
    """

    # Skip W&B when it is turned off
    if not wandb_cfg.enabled or os.environ.get("WANDB_MODE") == "disabled":
        return False

    # Accept an API key from the environment
    if os.environ.get("WANDB_API_KEY"):
        return True

    # Look for the key where `wandb login` stores it: ~/.netrc, or %USERPROFILE%\_netrc on Windows
    netrc_files = [os.environ.get("NETRC"), Path.home() / ".netrc", Path.home() / "_netrc"]

    return any(f and Path(f).exists() and "api.wandb.ai" in Path(f).read_text() for f in netrc_files)


class RunLog:
    """Bookkeeping for one run folder, the same for every entry point.

    Keeps run_info.json (status, git commit, host, GPU, Slurm job, W&B link) up to date, appends log() calls to
    metrics.jsonl, and mirrors both to W&B when it's available. A resumed run keeps its start time and W&B run.
    """

    def __init__(self, cfg: DictConfig, run_dir: Path, device: str, fields: dict, tags=(), kind="eval"):
        """Describe the run, start or continue its W&B run if available, and write run_info.json."""

        self.run_dir, self.start = Path(run_dir), time.time()
        self.info = self._describe_run(cfg, device, fields, kind)
        self.wandb = self._start_wandb(cfg, tags, kind) if wandb_available(cfg.wandb) else None

        self.write()

    def _describe_run(self, cfg: DictConfig, device: str, fields: dict, kind: str) -> dict:
        """Collect the run's headline settings, code version and machine, continuing any earlier attempt, and return
        them as run_info.json's fields."""

        import torch   # here, so tools that only read runs (make jobs) don't load it

        previous = self._previous_info()
        git = git_commit()

        return {
            "status": "running", "error": None, "kind": kind, "experiment": cfg.get("experiment_name"), **fields,
            "overrides": list(HydraConfig.get().overrides.task), "git_commit": git.commit, "git_dirty": git.dirty,
            "host": socket.gethostname(), "device": str(device),
            "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "started": previous.get("started", datetime.now().isoformat(timespec="seconds")),
            "resumes": previous.get("resumes", 0) + 1 if previous else 0,
            "finished": None, "duration_s": None, "wandb_url": None, "wandb_id": previous.get("wandb_id"),
        }

    def _start_wandb(self, cfg: DictConfig, tags, kind: str):
        """Start the W&B run, or continue this folder's earlier one, grouped by experiment, record its link in info,
        and return it."""

        import wandb

        run = wandb.init(
            project=cfg.wandb.project, entity=cfg.wandb.entity, dir=str(self.run_dir), job_type=kind,
            id=self.info["wandb_id"], resume="allow", name=f"{cfg.run_name}-{self.run_dir.name}",
            group=cfg.get("experiment_name"), tags=list(tags),
            config={**OmegaConf.to_container(cfg, resolve=True), "run": self.info})
        self.info.update(wandb_url=run.get_url(), wandb_id=run.id)

        return run

    def _previous_info(self) -> dict:
        """Read run_info.json left by an earlier attempt in this folder, or return {} for a new run."""

        path = self.run_dir / "run_info.json"

        return json.loads(path.read_text()) if path.exists() else {}

    def write(self) -> None:
        """Write the run's current info to run_info.json."""

        with open(self.run_dir / "run_info.json", "w") as f:
            json.dump(self.info, f, indent=2)

    def log(self, metrics: dict, step: int | None = None) -> None:
        """Append one row to metrics.jsonl and W&B, e.g. log({"train/loss": 0.3}, step=100)."""

        row = {"step": step, **metrics} if step is not None else dict(metrics)

        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

        # Mirror the row to W&B when it's available
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self, table: pd.DataFrame | None = None, error: BaseException | None = None,
               step_col="n_selected") -> None:
        """Record the outcome, upload the table (one row per step_col, and per chooser or method if it has one) and
        close the W&B run."""

        # Record the outcome locally
        self.info.update(status="failed" if error else "done", error=repr(error) if error else None,
                         finished=datetime.now().isoformat(timespec="seconds"),
                         duration_s=round(time.time() - self.start))
        self.write()

        # Stop here when there is no W&B run to close
        if self.wandb is None:
            return

        # Upload the table and the run's files, then close the W&B run
        if table is not None:
            self._log_table(table, step_col)

        self.wandb.summary.update({"status": self.info["status"], "duration_s": self.info["duration_s"]})
        self.wandb.finish(exit_code=1 if error else 0)

    def _log_table(self, table: pd.DataFrame, step_col: str) -> None:
        """Plot every numeric column per group against questions asked, and save the run's files as an artifact."""

        import wandb

        # Plot each metric against questions asked, one series per group (W&B globs only match suffixes, so each
        # group's prefix gets its own definition)
        metrics = [column for column in table.select_dtypes("number").columns if column != step_col]
        group_col = group_column(table)
        prefix = (lambda row: f"{row[group_col]}/") if group_col else (lambda row: "")
        self.wandb.define_metric("questions_asked")

        # Plot each group's metrics against questions asked
        for group in table[group_col].unique() if group_col else []:
            self.wandb.define_metric(f"{group}/*", step_metric="questions_asked")

        # Log each step's metrics, prefixed by group
        for step, rows in table.groupby(step_col):
            values = {f"{prefix(row)}{metric}": row[metric] for _, row in rows.iterrows() for metric in metrics}
            self.wandb.log({"questions_asked": step, **values})

        # Save the full table and the run's files as an artifact
        self.wandb.log({"metrics": wandb.Table(dataframe=table)})
        artifact = wandb.Artifact(f"results-{self.wandb.id}", type="results")

        # Add the run's files that exist
        for name in UPLOADED_FILES:
            if (self.run_dir / name).exists():
                artifact.add_file(str(self.run_dir / name))

        self.wandb.log_artifact(artifact)
