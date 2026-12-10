import itertools
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import hydra
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from experiments.bank import CountryBank
from experiments.checkpoint import Checkpointer, TrainingState
from experiments.common import Progress, RunContext, load_run_config, run_experiment
from experiments.costs import METER, Cost
from experiments.elicitors.qa_model import (QAModel, encode_transcripts, explicit_prompt, load_tokenizer,
                                            sequence_prompt, sequence_transcript)
from experiments.histories import (ExplicitExample, HistorySampler, ImplicitExample, TranscriptExample,
                                  TranscriptSampler, explicit_examples)
from experiments.infogain import smooth_answers

# The learning rate decays to this fraction of its peak, so late steps still learn
MIN_LR_FRACTION = 0.1


@dataclass
class Batch:
    """Prompts and their training targets; info_gains (implicit task only) are for metrics.

    A batch of transcripts (sequence_full) has token_ids and positions instead: a target for every answer
    position, flattened in order, and prompts only for reference.
    """

    prompts: list[str]
    targets: torch.Tensor
    info_gains: torch.Tensor | None = None
    token_ids: list[list[int]] | None = None
    positions: list[list[int]] | None = None

    def logits(self, model: QAModel) -> torch.Tensor:
        """Run the model on the batch and return one logit per prompt, or per answer position of each transcript."""

        # Score single prompts, or every answer position of each transcript
        if self.positions is None:
            return model(self.prompts)

        return model.forward_positions(self.token_ids, self.positions)

    @staticmethod
    def concat(batches: list["Batch"]) -> "Batch":
        """Join batches into one, in order, and return it."""

        prompts = list(itertools.chain.from_iterable(batch.prompts for batch in batches))
        targets = torch.cat([batch.targets for batch in batches])
        info_gains = None if batches[0].info_gains is None else torch.cat([batch.info_gains for batch in batches])

        return Batch(prompts, targets, info_gains)


# The val data of a task: (countries, questions) per setting (bank.eval_blocks)
ValBlocks = dict[str, tuple[list[int], list[int]]]


class Task(Protocol):
    """What the Trainer needs from a training task: data, batching, a loss and validation metrics.

    val_sets holds fixed val examples per setting; each setting's loss is logged and picks its checkpoint
    (best_<setting>), and their mean picks best.
    """

    val_sets: dict[str, list]
    label_smoothing: float   # applied to the targets in training only, so val loss is comparable across values

    def train_stream(self, step: int) -> Iterator:
        """Yield training examples endlessly, starting from this step of a (possibly resumed) run."""

    def batch(self, examples: list) -> Batch:
        """Turn examples into prompts and targets."""

    def loss(self, model: QAModel, logits: torch.Tensor, batch: Batch, reduction="mean") -> torch.Tensor:
        """Compute the training loss of a batch: its mean, or (reduction="none") one per example."""

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        """Compute the task's validation metrics, besides the loss."""


class ExplicitTask:
    """Teach f(country, question) -> P(yes) with BCE on the answers of the training questions."""

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]], val_blocks: ValBlocks):
        # Collect every training cell: a known answer of a training country to a training question
        self.bank, self.label_smoothing = bank, task_cfg.label_smoothing
        self.train_examples = list(explicit_examples(bank, split["train"], country_split["train"]))

        self.val_sets = {}

        # Draw a fixed random subset of each val block's cells, shuffled with the run's seed
        for name, (countries, questions) in val_blocks.items():
            val_examples = list(explicit_examples(bank, questions, countries))
            random.Random(seed).shuffle(val_examples)
            self.val_sets[name] = val_examples[:task_cfg.n_val]

        # Shuffle the training examples with their own generator
        self.rng = random.Random(seed)

    def train_stream(self, step: int) -> Iterator[ExplicitExample]:
        """Yield the training examples endlessly, reshuffled each epoch (a resumed run starts a new shuffle)."""

        # Reshuffle and replay the training examples forever
        while True:
            self.rng.shuffle(self.train_examples)
            yield from self.train_examples

    def batch(self, examples: list[ExplicitExample]) -> Batch:
        """Write each cell's explicit prompt and return the batch, with the 0/1 answers as targets."""

        prompts = [explicit_prompt(self.bank.country_name(example.country), self.bank.question_text(example.question))
                   for example in examples]
        answers = torch.tensor([example.answer for example in examples])

        return Batch(prompts, answers.float())

    def loss(self, model: QAModel, logits: torch.Tensor, batch: Batch, reduction="mean") -> torch.Tensor:
        """Compute the BCE between the logits and the answers."""
        return F.binary_cross_entropy_with_logits(logits, batch.targets.to(logits.device), reduction=reduction)

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        """Return the accuracy and Brier score of the predicted P(yes) against the answers."""

        p_yes, answers = torch.sigmoid(logits).cpu(), batch.targets

        return {"accuracy": float(((p_yes > 0.5) == (answers > 0.5)).float().mean()),
                "brier": float(((p_yes - answers) ** 2).mean())}


class ImplicitTask:
    """Teach g(history, question) -> P*(yes | history, question) on HistorySampler examples, with soft-label BCE;
    IG follows as H_b(P(yes))."""

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]], val_blocks: ValBlocks):
        self.bank, self.seed = bank, seed
        self.label_smoothing = task_cfg.label_smoothing

        # Sample training histories over the training questions and countries
        history_cfg = OmegaConf.to_container(task_cfg.history)
        self.sampler = HistorySampler(bank, split["train"], seed=seed, countries=country_split["train"],
                                      **history_cfg)

        self.val_sets = {}

        # Sample fixed val histories per block; the exact targets' posterior covers only the block's countries
        for name, (countries, questions) in val_blocks.items():
            val_sampler = HistorySampler(bank, questions, seed=seed + 1, countries=countries, **history_cfg)
            self.val_sets[name] = list(itertools.islice(val_sampler, task_cfg.n_val))

    def train_stream(self, step: int) -> Iterator[ImplicitExample]:
        """Yield training examples endlessly; a resumed run reseeds by step instead of replaying the stream."""

        # Reseed the sampler on a resume, so it doesn't replay the histories from the start
        if step > 0:
            self.sampler.rng.seed(self.seed + step)

        return iter(self.sampler)

    def batch(self, examples: list[ImplicitExample]) -> Batch:
        """Write each example's history and question as a prompt and return the batch, with the exact P*(yes) as
        targets and the exact information gains for metrics."""

        prompts = []

        # Write each example's history and candidate question as a transcript prompt
        for example in examples:
            history_text = [(self.bank.question_text(question), answer) for question, answer in example.history]
            prompts.append(sequence_prompt(history_text, self.bank.question_text(example.question)))

        return Batch(prompts, torch.tensor([example.p_yes for example in examples]),
                     torch.tensor([example.info_gain for example in examples]))

    def loss(self, model: QAModel, logits: torch.Tensor, batch: Batch, reduction="mean") -> torch.Tensor:
        """Compute the soft-label BCE between the logits and the exact P*(yes)."""
        return F.binary_cross_entropy_with_logits(logits, batch.targets.to(logits.device), reduction=reduction)

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        """Compare the predicted information gains with the exact ones: their mean error and, given enough
        examples, their rank correlation."""

        predicted, actual = model.info_gain_from_logits(logits).cpu(), batch.info_gains
        metrics = {"ig_mae": float((predicted - actual).abs().mean())}

        # Add the rank correlation once there are enough examples for it
        if len(actual) > 2:
            metrics["ig_spearman"] = spearman(predicted, actual)

        return metrics


class SequenceTask(ImplicitTask):
    """Teach P(answer | history, question) with BCE on the hidden country's actual answer, as a language model
    learns from Q/A transcripts; the sequence elicitor turns it into target-directed information gain.

    Candidates are drawn from the country's known questions, so every example has an answer to learn.
    """

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]], val_blocks: ValBlocks):
        # Reject histories whose candidates may lack a known answer to train on
        if task_cfg.history.candidates != "known":
            raise ValueError("the sequence approach needs history.candidates=known")

        super().__init__(task_cfg, bank, split, seed, country_split, val_blocks)

    def batch(self, examples: list[ImplicitExample]) -> Batch:
        """Build the implicit batch, then replace its targets with the hidden country's 0/1 answers."""

        batch = super().batch(examples)
        batch.targets = torch.tensor([float(self.bank.answers[example.country, example.question])
                                      for example in examples])

        return batch

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        """Return the implicit task's metrics, plus the accuracy of the predicted answers."""

        metrics = super().metrics(model, logits, batch)
        p_yes = torch.sigmoid(logits).cpu()
        metrics["accuracy"] = float(((p_yes > 0.5) == (batch.targets > 0.5)).float().mean())

        return metrics


class TranscriptTraining:
    """Training on whole transcripts (TranscriptSampler), as Wang et al. (2025) meta-train: each example is one
    training country's answers in a row, with a loss on every answer given the ones before it, in one pass.

    Mixed into a single-answer task, whose val examples stay as they are, so val metrics compare with it. Every
    prompt is the start of a transcript (sequence_prompt), so the model is asked in the format it trained on.
    soft_labels: train on the exact P*(yes) at each answer (implicit) instead of the country's 0/1 answer (sequence).
    """

    needs_tokenizer = True
    soft_labels = False

    def _setup_transcripts(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                           country_split: dict[str, list[int]] | None, tokenizer, max_length: int | None) -> None:
        """Set up the tokenizer and the sampler of training transcripts."""

        self.tokenizer, self.max_length = tokenizer, max_length
        self.sampler = TranscriptSampler(bank, split["train"], seed=seed, countries=country_split["train"],
                                         soft_labels=self.soft_labels, target_eps=task_cfg.history.target_eps,
                                         **OmegaConf.to_container(task_cfg.transcript))

    def batch(self, examples: list) -> Batch:
        """Tokenize transcripts and return the batch, with a target at every answer kept after truncation; hand
        single-answer (val) examples to the task's own batching."""

        # Hand single-answer val examples to the task's own batching
        if not isinstance(examples[0], TranscriptExample):
            return super().batch(examples)

        # Write each transcript and find the token at which each answer is predicted
        texts, answer_ends = zip(*[sequence_transcript([(self.bank.question_text(question), answer)
                                                         for question, answer in example.pairs])
                                   for example in examples])
        token_ids, positions, kept = encode_transcripts(self.tokenizer, list(texts), list(answer_ends),
                                                        self.max_length)

        targets = []

        # Add each transcript's labels for the answers kept
        for example, example_kept in zip(examples, kept):
            labels = example.p_yes if self.soft_labels else [float(answer) for _, answer in example.pairs]
            targets += [label for label, keep in zip(labels, example_kept) if keep]

        return Batch(list(texts), torch.tensor(targets, dtype=torch.float32), token_ids=token_ids,
                     positions=positions)


class SequenceFullTask(TranscriptTraining, SequenceTask):
    """The sequence task trained on whole transcripts: the country's 0/1 answer at every position."""

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]], val_blocks: ValBlocks, tokenizer=None,
                 max_length: int | None = None):
        SequenceTask.__init__(self, task_cfg, bank, split, seed, country_split, val_blocks)
        self._setup_transcripts(task_cfg, bank, split, seed, country_split, tokenizer, max_length)


class ImplicitFullTask(TranscriptTraining, ImplicitTask):
    """The implicit task trained on whole transcripts: the exact P*(yes | answers before, question) at every
    position, so one pass teaches every history length of the transcript."""

    soft_labels = True

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]], val_blocks: ValBlocks, tokenizer=None,
                 max_length: int | None = None):
        ImplicitTask.__init__(self, task_cfg, bank, split, seed, country_split, val_blocks)
        self._setup_transcripts(task_cfg, bank, split, seed, country_split, tokenizer, max_length)


# The task training each approach in each format
TASKS: dict[tuple[str, str], type[Task]] = {
    ("explicit", "cells"): ExplicitTask,
    ("implicit", "single"): ImplicitTask, ("implicit", "transcript"): ImplicitFullTask,
    ("sequence", "single"): SequenceTask, ("sequence", "transcript"): SequenceFullTask}


def spearman(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """Measure how well predicted ranks the examples in actual's order (Spearman correlation, ties arbitrary)."""

    def ranks(values):
        return values.argsort().argsort().float()

    return float(torch.corrcoef(torch.stack([ranks(predicted), ranks(actual)]))[0, 1])


def micro_batch(backbone: DictConfig, format: str, batch_size: int) -> int:
    """Return the examples per forward pass: the backbone's limit for this format where a whole batch doesn't fit
    in memory, otherwise the whole batch."""

    size = (backbone.get("micro_batch") or {}).get(format, batch_size)

    # Reject a micro-batch that doesn't divide the batch evenly
    if batch_size % size:
        raise ValueError(f"batch_size {batch_size} isn't a multiple of {backbone.name}'s micro_batch {size}")

    return size


def lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    """Return the factor that scales the peak learning rate at this step: warm up linearly, then decay along a
    cosine to MIN_LR_FRACTION."""

    # Warm up linearly over the first steps
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1)

    return MIN_LR_FRACTION + (1 - MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    """Trains one model on one task, evaluating, logging and checkpointing as configured."""

    def __init__(self, run: RunContext):
        # Read the config and seed the random number generators
        self.cfg, self.optim_cfg, self.log, self.run_dir = run.cfg, run.cfg.optim, run.log, run.run_dir
        self.micro_batch = micro_batch(self.cfg.backbone, self.cfg.approach.format, self.optim_cfg.batch_size)
        torch.manual_seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        # Build the task, the model and the optimizer, resuming from the last checkpoint if there is one
        self.task = self._build_task()
        self.checkpointer = Checkpointer(run.run_dir)
        resuming = self.checkpointer.can_resume()
        self.model = self._build_model(run.device, resuming)
        self._build_optimizer()

        # Restore the training state and continue the example stream from its step
        self.state, self.evals_without_improvement = self._restore(resuming), 0
        self.stream = self.task.train_stream(self.state.step)
        self.train_cost, self.val_cost = Cost(), Cost()   # LLM work and time in this attempt (not before a resume)

    def _build_task(self) -> Task:
        """Build and return the approach's task in its format, from the shared question and country split."""

        bank, approach = CountryBank.load(), self.cfg.approach
        task_class = TASKS[(approach.name, approach.format)]

        extra = {}

        # Pass the tokenizer and max length only to the tasks that ask for them
        if getattr(task_class, "needs_tokenizer", False):
            extra = {"tokenizer": load_tokenizer(self.cfg.backbone.base), "max_length": self.cfg.backbone.max_length}

        return task_class(approach, bank, bank.split(**self.cfg.split), self.cfg.seed,
                          bank.split_countries(**self.cfg.split),
                          bank.eval_blocks("val", list(self.cfg.val_settings), **self.cfg.split), **extra)

    def _build_model(self, device: str, resuming: bool) -> QAModel:
        """Load the model in training mode, from the last checkpoint if this run was stopped, and return it."""

        adapter = str(self.checkpointer.last) if resuming else None
        model = QAModel(self.cfg.backbone, device, adapter=adapter, trainable=True)
        model.train()

        return model

    def _build_optimizer(self) -> None:
        """Set up AdamW over the trainable weights, with the warmup + cosine learning-rate schedule."""

        # Collect the trainable weights and report how many there are
        self.params = [param for param in self.model.parameters() if param.requires_grad]
        print(f"trainable parameters: {sum(param.numel() for param in self.params):,}")

        # Build the optimizer and its learning-rate schedule
        self.optimizer = torch.optim.AdamW(self.params, lr=self.optim_cfg.lr, weight_decay=self.optim_cfg.weight_decay)
        warmup_steps, max_steps = self.optim_cfg.warmup_steps, self.optim_cfg.max_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: lr_multiplier(step, warmup_steps, max_steps))

    def _restore(self, resuming: bool) -> TrainingState:
        """Return the saved training state when resuming, restoring the optimizer and scheduler, or a fresh state at
        step 0."""

        # Start from step 0 on a fresh run
        if not resuming:
            return TrainingState(0, float("inf"))

        # Restore the saved state and record where the run resumed
        state = self.checkpointer.restore(self.optimizer, self.scheduler)
        print(f"resumed from {self.checkpointer.last} at step {state.step}")
        self.log.log({"resumed_at": state.step}, step=state.step)

        return state

    def run(self) -> None:
        """Train until max_steps, or until validation stops improving for `patience` evals, and record the steps and
        costs in the run's info."""

        # Show a progress bar with the training loss (max_steps is a bound: early stopping may end sooner)
        self.progress = Progress(self.run_dir, self.optim_cfg.max_steps, initial=self.state.step, desc="train")

        # Train until max_steps, or until early stopping breaks out
        while self.state.step < self.optim_cfg.max_steps:
            # Take a training step and count its cost
            with METER.measure() as cost:
                train_loss, grad_norm = self.train_step()
            self.train_cost += cost

            # Advance the step counter and the progress bar
            step = self.state.step + 1
            self.state = self.state._replace(step=step)
            finished = step == self.optim_cfg.max_steps
            self.progress.update(1)

            # Log training progress
            if step % self.cfg.log_every == 0:
                self.log.log({"train/loss": train_loss, "train/lr": self.scheduler.get_last_lr()[0],
                              "train/grad_norm": grad_norm, "cost/train_padded_tokens": self.train_cost.padded_tokens,
                              "cost/train_s": self.train_cost.seconds}, step=step)
                self.progress.set_postfix(loss=f"{train_loss:.4f}", refresh=False)

            # Evaluate, keep the best model, and stop early if validation has stalled
            if step % self.cfg.eval_every == 0 or finished:
                self.evaluate(train_loss)

                # Stop once validation hasn't improved for patience evals
                if self.cfg.patience is not None and self.evals_without_improvement >= self.cfg.patience:
                    tqdm.write(f"no val improvement in {self.evals_without_improvement} evals, stopping")
                    self.save_last()
                    break

            # Save the resume point
            if step % self.cfg.save_every == 0 or finished:
                self.save_last()

        # Record how far training went and what it cost
        self.progress.close()
        self.log.info["steps"] = self.state.step
        self.log.info["costs"] = {"train": self.train_cost.as_dict(), "val": self.val_cost.as_dict()}

    def train_step(self) -> tuple[float, float]:
        """Take one optimizer step over batch_size examples, in passes of micro_batch, and return the loss and the
        gradient norm."""

        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_passes = self.optim_cfg.batch_size // self.micro_batch

        # Accumulate gradients over the micro-batches, each with its share of the loss
        for _ in range(n_passes):
            batch = self.task.batch(list(itertools.islice(self.stream, self.micro_batch)))
            batch.targets = smooth_answers(batch.targets, self.task.label_smoothing)
            loss = self.task.loss(self.model, batch.logits(self.model), batch) / n_passes
            loss.backward()
            total_loss += float(loss)

        # Clip the gradients and update the weights and learning rate
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.optim_cfg.max_grad_norm))
        self.optimizer.step()
        self.scheduler.step()

        return total_loss, grad_norm

    def evaluate(self, train_loss: float) -> None:
        """Score the validation examples, log them, and save the model if it's the best so far."""

        # Score the validation examples and count the cost
        with METER.measure() as cost:
            val_metrics, example_losses = validation_metrics(self.model, self.task, self.optim_cfg.eval_batch_size)
        self.val_cost += cost

        # Log the val metrics
        self.log.log({f"val/{name}": value for name, value in val_metrics.items()}, step=self.state.step)
        tqdm.write(f"step {self.state.step}: train {train_loss:.4f} "
              + " ".join(f"val/{name} {value:.4f}" for name, value in val_metrics.items()))

        improved = False

        # Save the best model by the mean val loss
        if val_metrics["loss"] < self.state.best_val_loss:
            self.state = self.state._replace(best_val_loss=val_metrics["loss"])
            self.checkpointer.save_best(self.model, example_losses=example_losses)
            self.log.info.update(best_step=self.state.step, best_val_loss=self.state.best_val_loss)
            improved = True

        # Save each setting's best model by its own loss
        for block in self.task.val_sets:
            loss = val_metrics.get(f"loss_{block}")

            # Save this setting's checkpoint when its loss improves
            if loss < self.state.best_block_losses.get(block, float("inf")):
                self.state = self.state._replace(best_block_losses={**self.state.best_block_losses, block: loss})
                self.checkpointer.save_best(self.model, f"best_{block}", example_losses)
                self.log.info.update({f"best_step_{block}": self.state.step, f"best_val_loss_{block}": loss})
                improved = True

        # Write the run info only when a checkpoint changed
        if improved:
            self.log.write()

        # Stop early only once no checkpoint is improving
        self.evals_without_improvement = 0 if improved else self.evals_without_improvement + 1

    def save_last(self) -> None:
        """Save the model, optimizer, scheduler and training state to last/, so a stopped run can resume."""
        self.checkpointer.save_last(self.model, self.optimizer, self.scheduler, self.state)


@torch.no_grad()
def validation_metrics(model: QAModel, task: Task, batch_size: int) -> tuple[dict[str, float], dict[str, list]]:
    """Score the task's validation examples and return each setting's mean loss and the task's metrics (named
    <metric>_<setting>), and "loss", the mean of the settings' losses. Also return every example's loss per
    setting."""

    model.eval()
    results, example_losses = {}, {}

    # Score each setting's val examples and record its metrics
    for block, examples in task.val_sets.items():
        batches, logits, losses = [], [], []

        # Run the model over each batch, keeping its logits and per-example losses
        for start in range(0, len(examples), batch_size):
            batch = task.batch(examples[start:start + batch_size])
            batch_logits = batch.logits(model)
            losses.append(task.loss(model, batch_logits, batch, reduction="none").float().cpu())
            batches.append(batch)
            logits.append(batch_logits.cpu())

        # Record the setting's mean loss, its metrics, and every example's loss
        losses = torch.cat(losses)
        metrics = task.metrics(model, torch.cat(logits), Batch.concat(batches))
        metrics = {"loss": float(losses.mean()), **metrics}
        results.update({f"{name}_{block}": value for name, value in metrics.items()})
        example_losses[block] = losses.tolist()

    # Return to training mode and add the mean loss over the settings
    model.train()
    results = {"loss": sum(results[f"loss_{block}"] for block in task.val_sets) / len(task.val_sets), **results}

    return results, example_losses


def with_resumed_config(cfg: DictConfig) -> DictConfig:
    """Return the resumed run's saved config when +resume is set, with this command's dotted overrides applied;
    otherwise return cfg unchanged."""

    resume = cfg.get("resume")

    # Use the config as given when the run isn't resumed
    if resume is None:
        return cfg

    saved = load_run_config(resume)

    # Apply this command's overrides, which may change settings but not swap config groups
    overrides = [override for override in HydraConfig.get().overrides.task if not override.startswith("+resume=")]

    # Reject overrides that would swap a config group
    for override in overrides:
        key = override.split("=", 1)[0]

        # Fail on a key that names a whole config group, not a setting
        if OmegaConf.is_dict(OmegaConf.select(saved, key)):
            raise ValueError(f"can't change config group {key!r} when resuming; start a new run instead")

    resumed = OmegaConf.merge(saved, OmegaConf.from_dotlist(overrides))
    resumed.resume = resume

    return resumed


def train(run: RunContext) -> None:
    """Train the configured model (the training entry point's experiment body)."""
    Trainer(run).run()


@hydra.main(version_base=None, config_path="../conf", config_name="train")
def main(cfg: DictConfig) -> None:
    """Train a model from the Hydra config, or resume one, and record the run's fields."""

    cfg = with_resumed_config(cfg)
    fields = {"model": cfg.run_name, "dataset": "countries", "approach": cfg.approach.name,
              "format": cfg.approach.format, "backbone": cfg.backbone.name, "seed": cfg.seed,
              "split": OmegaConf.to_container(cfg.split), "max_steps": cfg.optim.max_steps}

    run_experiment(cfg, "train", fields, [cfg.approach.name, cfg.approach.format, cfg.backbone.name], train)


if __name__ == "__main__":
    main()
