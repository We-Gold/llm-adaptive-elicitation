import json
import random
from pathlib import Path
from typing import NamedTuple

import torch

from experiments.paths import resolve


class TrainingState(NamedTuple):
    """The training progress saved in last/, besides the model and optimizer: the step and the best val losses."""

    step: int
    best_val_loss: float
    best_block_losses: dict = {}   # best val loss per setting (best_<setting>/)


def checkpoint_dir(run_dir: str | Path, name: str) -> Path:
    """Return the folder of a training run's checkpoint: best, best_<setting> or last."""
    return Path(resolve(run_dir)) / "checkpoints" / name


class Checkpointer:
    """A training run's checkpoints.

    best/ holds the model at the best validation loss (the mean over the val settings), and best_<setting>/ the
    model at each setting's best loss (best_new_questions, ...). last/ also holds the optimizer, scheduler, RNG
    state and step, so a stopped run continues exactly where it left off.
    """

    def __init__(self, run_dir: Path):
        self.best, self.last = checkpoint_dir(run_dir, "best"), checkpoint_dir(run_dir, "last")

    def can_resume(self) -> bool:
        """Check whether last/ holds a full training state."""
        return (self.last / "state.pt").exists()

    def save_best(self, model, name="best", example_losses: dict[str, list] | None = None) -> None:
        """Save the model as the best so far (by the mean val loss, or by one block's as best_<block>), with every
        val example's loss at this step (val_losses.json, per block) for paired comparisons between runs."""

        path = self.best.parent / name
        model.save(path)

        # Keep the per-example val losses when the caller has them, for comparing runs example by example
        if example_losses is not None:
            (path / "val_losses.json").write_text(json.dumps(example_losses))

    def save_last(self, model, optimizer, scheduler, state: TrainingState) -> None:
        """Save the model and everything needed to resume training from this step to last/."""

        model.save(self.last)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": state.step,
                    "best_val_loss": state.best_val_loss, "best_block_losses": state.best_block_losses,
                    "rng": {"torch": torch.get_rng_state(), "python": random.getstate()}}, self.last / "state.pt")

    def restore(self, optimizer, scheduler) -> TrainingState:
        """Restore the optimizer, scheduler and RNG state saved in last/ (the model is loaded separately), and return
        the saved training state."""

        saved = torch.load(self.last / "state.pt", map_location="cpu", weights_only=False)

        # Restore the optimizer and scheduler
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])

        # Restore the random number generators, so a resumed run draws the same batches
        torch.set_rng_state(saved["rng"]["torch"])
        random.setstate(saved["rng"]["python"])

        return TrainingState(saved["step"], saved["best_val_loss"], saved.get("best_block_losses", {}))
