"""Run logging: run_info.json in every run folder, and optionally a Weights & Biases run."""
import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from experiments.paths import ROOT


def git_commit():
    """(commit, dirty). Turing has no .git, so `make turing-push` leaves the commit in GIT_COMMIT."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        return commit.stdout.strip(), bool(status.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        stamp = ROOT / "GIT_COMMIT"
        if stamp.exists():
            commit, state = stamp.read_text().split()
            return commit, state == "dirty"
        return None, None


def wandb_available(cfg):
    if not cfg.enabled or os.environ.get("WANDB_MODE") == "disabled":
        return False
    if os.environ.get("WANDB_MODE") == "offline" or os.environ.get("WANDB_API_KEY"):
        return True
    # where `wandb login` stores the key: ~/.netrc, or %USERPROFILE%\_netrc on Windows
    files = [os.environ.get("NETRC"), Path.home() / ".netrc", Path.home() / "_netrc"]
    return any(f and Path(f).exists() and "api.wandb.ai" in Path(f).read_text() for f in files)


class RunLog:
    def __init__(self, cfg, out_dir, device):
        self.out_dir, self.start = out_dir, time.time()
        hc = HydraConfig.get()
        commit, dirty = git_commit()
        self.info = {
            "status": "running", "error": None,
            "model": cfg.model.name, "dataset": cfg.dataset.name, "methods": list(cfg.methods),
            "n_trials": cfg.n_trials, "seed": cfg.seed, "proportion": cfg.proportion,
            "trial_length": cfg.trial_length, "overrides": list(hc.overrides.task),
            "git_commit": commit, "git_dirty": dirty, "host": socket.gethostname(), "device": device,
            "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "started": datetime.now().isoformat(timespec="seconds"), "finished": None, "duration_s": None,
            "wandb_url": None,
        }
        self.wandb = None
        if wandb_available(cfg.wandb):
            import wandb
            sweep = Path(hc.sweep.dir) if hc.mode == RunMode.MULTIRUN else None
            self.wandb = wandb.init(
                project=cfg.wandb.project, entity=cfg.wandb.entity, dir=str(out_dir),
                name=f"{cfg.model.name}-{cfg.dataset.name}-{out_dir.name}",
                group=f"{sweep.parent.name}/{sweep.name}" if sweep else None,
                tags=[cfg.model.name, cfg.dataset.name, *cfg.methods],
                config={**OmegaConf.to_container(cfg, resolve=True), "run": self.info})
            self.wandb.define_metric("questions_asked")
            self.wandb.define_metric("*", step_metric="questions_asked")
            self.info["wandb_url"] = self.wandb.get_url()
        self.write()

    def write(self):
        with open(self.out_dir / "run_info.json", "w") as f:
            json.dump(self.info, f, indent=2)

    def finish(self, table=None, error=None):
        self.info.update(status="failed" if error else "done", error=repr(error) if error else None,
                         finished=datetime.now().isoformat(timespec="seconds"),
                         duration_s=round(time.time() - self.start))
        self.write()
        if self.wandb is None:
            return
        if table is not None:
            import wandb
            metrics = ["accuracy", "nll", "brier", "ece", "ece2", "confidence"]
            for n, rows in table.groupby("n_selected"):
                self.wandb.log({"questions_asked": n,
                                **{f"{r.method}/{m}": r[m] for _, r in rows.iterrows() for m in metrics}})
            self.wandb.log({"metrics": wandb.Table(dataframe=table)})
            artifact = wandb.Artifact(f"results-{self.wandb.id}", type="results")
            for name in ("results.json", "metrics.csv", "run_info.json"):
                artifact.add_file(str(self.out_dir / name))
            self.wandb.log_artifact(artifact)
        self.wandb.summary.update({"status": self.info["status"], "duration_s": self.info["duration_s"]})
        self.wandb.finish(exit_code=1 if error else 0)
