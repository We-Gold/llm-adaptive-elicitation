import random
from pathlib import Path
from typing import NamedTuple

import torch

from experiments.paths import resolve


class TrainingState(NamedTuple):
    step: int
    best_val_loss: float


def checkpoint_dir(run_dir: str | Path, name: str) -> Path:
    """Return the folder of a training run's checkpoint: best or last."""
    return Path(resolve(run_dir)) / "checkpoints" / name


class Checkpointer:
    """A training run's checkpoints.

    best/ holds the model at the best validation loss. last/ also holds the optimizer, scheduler, RNG state and
    step, so a stopped run continues exactly where it left off.
    """

    def __init__(self, run_dir: Path):
        self.best, self.last = checkpoint_dir(run_dir, "best"), checkpoint_dir(run_dir, "last")

    def can_resume(self) -> bool:
        """Check whether last/ holds a full training state."""
        return (self.last / "state.pt").exists()

    def save_best(self, model) -> None:
        """Save the model as the best so far."""
        model.save(self.best)

    def save_last(self, model, optimizer, scheduler, state: TrainingState) -> None:
        """Save the model and everything needed to resume training from this step."""
        model.save(self.last)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": state.step,
                    "best_val_loss": state.best_val_loss,
                    "rng": {"torch": torch.get_rng_state(), "python": random.getstate()}}, self.last / "state.pt")

    def restore(self, optimizer, scheduler) -> TrainingState:
        """Load the optimizer, scheduler and RNG state saved in last/ (the model is loaded separately)."""
        saved = torch.load(self.last / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"]["torch"])
        random.setstate(saved["rng"]["python"])
        return TrainingState(saved["step"], saved["best_val_loss"])
