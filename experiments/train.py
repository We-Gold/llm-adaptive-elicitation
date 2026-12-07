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
from experiments.common import RunContext, load_run_config, run_experiment
from experiments.costs import METER, Cost
from experiments.elicitors.qa_model import (PROMPTS, QAModel, encode_transcripts, explicit_prompt,
                                            load_tokenizer, sequence_transcript)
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
        """Run the model on the batch: one logit per prompt, or per answer position of each transcript."""
        if self.positions is None:
            return model(self.prompts)
        return model.forward_positions(self.token_ids, self.positions)

    @staticmethod
    def concat(batches: list["Batch"]) -> "Batch":
        """Join batches into one, in order."""
        prompts = list(itertools.chain.from_iterable(batch.prompts for batch in batches))
        targets = torch.cat([batch.targets for batch in batches])
        info_gains = None if batches[0].info_gains is None else torch.cat([batch.info_gains for batch in batches])
        return Batch(prompts, targets, info_gains)


# The val data of a task: (countries, questions) per block (bank.eval_blocks); one block named "" unless the split
# holds out countries and questions at once
ValBlocks = dict[str, tuple[list[int] | None, list[int]]]


def default_val_blocks(split: dict[str, list[int]], country_split: dict[str, list[int]] | None) -> ValBlocks:
    """One val block: the split's val questions and val countries (all countries without a country split)."""
    return {"": ((country_split or {}).get("val"), split["val"])}


class Task(Protocol):
    """What the Trainer needs from a training task: data, batching, a loss and validation metrics.

    val_sets holds fixed val examples per val block; each block's loss is logged, and their mean picks the best
    checkpoint (each block's own picks best_<block> when there are several).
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
                 country_split: dict[str, list[int]] | None = None, val_blocks: ValBlocks | None = None):
        self.bank, self.label_smoothing = bank, task_cfg.label_smoothing
        self.train_examples = list(explicit_examples(bank, split["train"], (country_split or {}).get("train")))

        # Score a fixed random subset of each val block's cells
        self.val_sets = {}
        for name, (countries, questions) in (val_blocks or default_val_blocks(split, country_split)).items():
            val_examples = list(explicit_examples(bank, questions, countries))
            random.Random(seed).shuffle(val_examples)
            self.val_sets[name] = val_examples[:task_cfg.n_val]
        self.rng = random.Random(seed)

    def train_stream(self, step: int) -> Iterator[ExplicitExample]:
        """Yield the training examples endlessly, reshuffled each epoch (a resumed run starts a new shuffle)."""
        while True:
            self.rng.shuffle(self.train_examples)
            yield from self.train_examples

    def batch(self, examples: list[ExplicitExample]) -> Batch:
        prompts = [explicit_prompt(self.bank.country_name(example.country), self.bank.question_text(example.question))
                   for example in examples]
        answers = torch.tensor([example.answer for example in examples])
        return Batch(prompts, answers.float())

    def loss(self, model: QAModel, logits: torch.Tensor, batch: Batch, reduction="mean") -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, batch.targets.to(logits.device), reduction=reduction)

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        p_yes, answers = torch.sigmoid(logits).cpu(), batch.targets
        return {"accuracy": float(((p_yes > 0.5) == (answers > 0.5)).float().mean()),
                "brier": float(((p_yes - answers) ** 2).mean())}


class ImplicitTask:
    """Teach g(history, question) -> IG on HistorySampler examples.

    The yes_prob head learns P*(yes | history, question) with soft-label BCE; the regression head learns IG*
    with MSE (Eq. 9).
    """

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]] | None = None, val_blocks: ValBlocks | None = None):
        self.bank, self.head, self.seed = bank, task_cfg.head, seed
        self.prompt = PROMPTS[task_cfg.get("prompt", "implicit")]
        self.label_smoothing = task_cfg.get("label_smoothing", 0.0)
        if self.label_smoothing and self.head != "yes_prob":
            raise ValueError("label_smoothing needs head=yes_prob")
        history_cfg = OmegaConf.to_container(task_cfg.history)
        self.sampler = HistorySampler(bank, split["train"], seed=seed, countries=(country_split or {}).get("train"),
                                      **history_cfg)

        # Fixed val examples per block; the exact targets' posterior covers only the block's countries
        self.val_sets = {}
        for name, (countries, questions) in (val_blocks or default_val_blocks(split, country_split)).items():
            val_sampler = HistorySampler(bank, questions, seed=seed + 1, countries=countries, **history_cfg)
            self.val_sets[name] = list(itertools.islice(val_sampler, task_cfg.n_val))

    def train_stream(self, step: int) -> Iterator[ImplicitExample]:
        """Yield training examples endlessly; a resumed run reseeds by step instead of replaying the stream."""
        if step > 0:
            self.sampler.rng.seed(self.seed + step)
        return iter(self.sampler)

    def batch(self, examples: list[ImplicitExample]) -> Batch:
        prompts = []
        for example in examples:
            history_text = [(self.bank.question_text(question), answer) for question, answer in example.history]
            prompts.append(self.prompt(history_text, self.bank.question_text(example.question)))
        info_gains = torch.tensor([example.info_gain for example in examples])
        targets = torch.tensor([example.p_yes for example in examples]) if self.head == "yes_prob" else info_gains
        return Batch(prompts, targets, info_gains)

    def loss(self, model: QAModel, logits: torch.Tensor, batch: Batch, reduction="mean") -> torch.Tensor:
        targets = batch.targets.to(logits.device)
        if self.head == "yes_prob":
            return F.binary_cross_entropy_with_logits(logits, targets, reduction=reduction)
        return F.mse_loss(model.info_gain_from_logits(logits), targets, reduction=reduction)

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        predicted, actual = model.info_gain_from_logits(logits).cpu(), batch.info_gains
        metrics = {"ig_mae": float((predicted - actual).abs().mean())}
        if len(actual) > 2:
            metrics["ig_spearman"] = spearman(predicted, actual)
        return metrics


class SequenceTask(ImplicitTask):
    """Teach P(answer | history, question) with BCE on the hidden country's actual answer, as a language model
    learns from Q/A transcripts; the sequence elicitor turns it into target-directed information gain.

    Candidates are drawn from the country's known questions, so every example has an answer to learn.
    """

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]] | None = None, val_blocks: ValBlocks | None = None):
        if task_cfg.head != "yes_prob" or task_cfg.history.candidates != "known":
            raise ValueError("the sequence task needs head=yes_prob and history.candidates=known")
        super().__init__(task_cfg, bank, split, seed, country_split, val_blocks)

    def batch(self, examples: list[ImplicitExample]) -> Batch:
        batch = super().batch(examples)
        batch.targets = torch.tensor([float(self.bank.answers[example.country, example.question])
                                      for example in examples])
        return batch

    def metrics(self, model: QAModel, logits: torch.Tensor, batch: Batch) -> dict[str, float]:
        metrics = super().metrics(model, logits, batch)
        p_yes = torch.sigmoid(logits).cpu()
        metrics["accuracy"] = float(((p_yes > 0.5) == (batch.targets > 0.5)).float().mean())
        return metrics


class TranscriptTraining:
    """Training on whole transcripts (TranscriptSampler), as Wang et al. (2025) meta-train: each example is one
    training country's answers in a row, with a loss on every answer given the ones before it, in one pass.

    Mixed into a single-answer task, whose val examples stay as they are, so val metrics compare with it. Needs the
    sequence prompt, the start of a transcript, so the model is asked at inference in the format it trained on.
    soft_labels: train on the exact P*(yes) at each answer (implicit) instead of the country's 0/1 answer (sequence).
    """

    needs_tokenizer = True
    soft_labels = False

    def _setup_transcripts(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                           country_split: dict[str, list[int]] | None, tokenizer, max_length: int | None) -> None:
        if task_cfg.get("prompt") != "sequence" or task_cfg.head != "yes_prob":
            raise ValueError(f"the {task_cfg.name} task needs prompt=sequence and head=yes_prob")
        self.tokenizer, self.max_length = tokenizer, max_length
        history = task_cfg.history
        self.sampler = TranscriptSampler(bank, split["train"], seed=seed, countries=(country_split or {}).get("train"),
                                         soft_labels=self.soft_labels, temperature=history.temperature,
                                         random_frac=history.random_frac, target_eps=history.target_eps,
                                         **OmegaConf.to_container(task_cfg.transcript))

    def batch(self, examples: list) -> Batch:
        if not isinstance(examples[0], TranscriptExample):
            return super().batch(examples)
        texts, answer_ends = zip(*[sequence_transcript([(self.bank.question_text(question), answer)
                                                         for question, answer in example.pairs])
                                   for example in examples])
        token_ids, positions, kept = encode_transcripts(self.tokenizer, list(texts), list(answer_ends),
                                                        self.max_length)
        targets = []
        for example, example_kept in zip(examples, kept):
            labels = example.p_yes if self.soft_labels else [float(answer) for _, answer in example.pairs]
            targets += [label for label, keep in zip(labels, example_kept) if keep]
        return Batch(list(texts), torch.tensor(targets, dtype=torch.float32), token_ids=token_ids,
                     positions=positions)


class SequenceFullTask(TranscriptTraining, SequenceTask):
    """The sequence task trained on whole transcripts: the country's 0/1 answer at every position."""

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]] | None = None, val_blocks: ValBlocks | None = None,
                 tokenizer=None, max_length: int | None = None):
        SequenceTask.__init__(self, task_cfg, bank, split, seed, country_split, val_blocks)
        self._setup_transcripts(task_cfg, bank, split, seed, country_split, tokenizer, max_length)


class ImplicitFullTask(TranscriptTraining, ImplicitTask):
    """The implicit task trained on whole transcripts: the exact P*(yes | answers before, question) at every
    position, so one pass teaches every history length of the transcript."""

    soft_labels = True

    def __init__(self, task_cfg: DictConfig, bank: CountryBank, split: dict[str, list[int]], seed: int,
                 country_split: dict[str, list[int]] | None = None, val_blocks: ValBlocks | None = None,
                 tokenizer=None, max_length: int | None = None):
        ImplicitTask.__init__(self, task_cfg, bank, split, seed, country_split, val_blocks)
        self._setup_transcripts(task_cfg, bank, split, seed, country_split, tokenizer, max_length)


TASKS: dict[str, type[Task]] = {"explicit": ExplicitTask, "implicit": ImplicitTask, "sequence": SequenceTask,
                                "sequence_full": SequenceFullTask, "implicit_full": ImplicitFullTask}


def spearman(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """Measure how well predicted ranks the examples in actual's order (Spearman correlation, ties arbitrary)."""
    def ranks(values):
        return values.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([ranks(predicted), ranks(actual)]))[0, 1])


def lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    """Scale the peak learning rate: warm up linearly, then decay along a cosine to MIN_LR_FRACTION."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1)
    return MIN_LR_FRACTION + (1 - MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    """Trains one model on one task, evaluating, logging and checkpointing as configured."""

    def __init__(self, run: RunContext):
        self.cfg, self.optim_cfg, self.log = run.cfg, run.cfg.optim, run.log
        torch.manual_seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        self.task = self._build_task()
        self.checkpointer = Checkpointer(run.run_dir)
        resuming = self.checkpointer.can_resume()
        self.model = self._build_model(run.device, resuming)
        self._build_optimizer()
        self.state, self.evals_without_improvement = self._restore(resuming), 0
        self.stream = self.task.train_stream(self.state.step)
        self.train_cost, self.val_cost = Cost(), Cost()   # LLM work and time in this attempt (not before a resume)

    def _build_task(self) -> Task:
        """Build the configured task's data from the shared question and country split."""
        bank = CountryBank.load()
        task_class = TASKS[self.cfg.task.name]
        extra = {}
        if getattr(task_class, "needs_tokenizer", False):
            extra = {"tokenizer": load_tokenizer(self.cfg.backbone.base), "max_length": self.cfg.backbone.max_length}
        return task_class(self.cfg.task, bank, bank.split(**self.cfg.split), self.cfg.seed,
                          bank.split_countries(**self.cfg.split), bank.eval_blocks("val", **self.cfg.split), **extra)

    def _build_model(self, device: str, resuming: bool) -> QAModel:
        """Load the model, from the last checkpoint if this run was stopped."""
        adapter = str(self.checkpointer.last) if resuming else None
        model = QAModel(self.cfg.backbone, self.cfg.task.head, device, adapter=adapter, trainable=True)
        if resuming:
            model.load_head(self.checkpointer.last)
        model.train()
        return model

    def _build_optimizer(self) -> None:
        """Set up AdamW over the trainable weights, with the warmup + cosine learning-rate schedule."""
        self.params = [param for param in self.model.parameters() if param.requires_grad]
        print(f"trainable parameters: {sum(param.numel() for param in self.params):,}")
        self.optimizer = torch.optim.AdamW(self.params, lr=self.optim_cfg.lr, weight_decay=self.optim_cfg.weight_decay)
        warmup_steps, max_steps = self.optim_cfg.warmup_steps, self.optim_cfg.max_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: lr_multiplier(step, warmup_steps, max_steps))

    def _restore(self, resuming: bool) -> TrainingState:
        """Load the saved training state when resuming, or start from step 0."""
        if not resuming:
            return TrainingState(0, float("inf"))
        state = self.checkpointer.restore(self.optimizer, self.scheduler)
        print(f"resumed from {self.checkpointer.last} at step {state.step}")
        self.log.log({"resumed_at": state.step}, step=state.step)
        return state

    def run(self) -> None:
        """Train until max_steps, or until validation stops improving for `patience` evals."""
        # A progress bar with the training loss, refreshed at most every 30 s so Slurm logs stay short
        self.progress = tqdm(total=self.optim_cfg.max_steps, initial=self.state.step, desc="train", mininterval=30)
        while self.state.step < self.optim_cfg.max_steps:
            with METER.measure() as cost:
                train_loss, grad_norm = self.train_step()
            self.train_cost += cost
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
                if self.cfg.patience is not None and self.evals_without_improvement >= self.cfg.patience:
                    tqdm.write(f"no val improvement in {self.evals_without_improvement} evals, stopping")
                    self.save_last()
                    break

            # Save the resume point
            if step % self.cfg.save_every == 0 or finished:
                self.save_last()
        self.progress.close()
        self.log.info["steps"] = self.state.step
        self.log.info["costs"] = {"train": self.train_cost.as_dict(), "val": self.val_cost.as_dict()}

    def train_step(self) -> tuple[float, float]:
        """Take one optimizer step over grad_accum batches, returning the loss and the gradient norm."""
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(self.optim_cfg.grad_accum):
            batch = self.task.batch(list(itertools.islice(self.stream, self.optim_cfg.batch_size)))
            batch.targets = smooth_answers(batch.targets, self.task.label_smoothing)
            loss = self.task.loss(self.model, batch.logits(self.model), batch) / self.optim_cfg.grad_accum
            loss.backward()
            total_loss += float(loss)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.optim_cfg.max_grad_norm))
        self.optimizer.step()
        self.scheduler.step()
        return total_loss, grad_norm

    def evaluate(self, train_loss: float) -> None:
        """Score the validation examples, log them, and save the model if it's the best so far."""
        with METER.measure() as cost:
            val_metrics, example_losses = validation_metrics(self.model, self.task, self.optim_cfg.eval_batch_size)
        self.val_cost += cost
        self.log.log({f"val/{name}": value for name, value in val_metrics.items()}, step=self.state.step)
        tqdm.write(f"step {self.state.step}: train {train_loss:.4f} "
              + " ".join(f"val/{name} {value:.4f}" for name, value in val_metrics.items()))

        # Keep the best model by the mean val loss, and, with several val blocks, by each block's own loss
        improved = False
        if val_metrics["loss"] < self.state.best_val_loss:
            self.state = self.state._replace(best_val_loss=val_metrics["loss"])
            self.checkpointer.save_best(self.model, example_losses=example_losses)
            self.log.info.update(best_step=self.state.step, best_val_loss=self.state.best_val_loss)
            improved = True
        for block in self.task.val_sets:
            loss = val_metrics.get(f"loss_{block}")
            if block and loss < self.state.best_block_losses.get(block, float("inf")):
                self.state = self.state._replace(best_block_losses={**self.state.best_block_losses, block: loss})
                self.checkpointer.save_best(self.model, f"best_{block}", example_losses)
                self.log.info.update({f"best_step_{block}": self.state.step, f"best_val_loss_{block}": loss})
                improved = True
        if improved:
            self.log.write()

        # Stop early only once no checkpoint is improving
        self.evals_without_improvement = 0 if improved else self.evals_without_improvement + 1

    def save_last(self) -> None:
        """Save the resume point."""
        self.checkpointer.save_last(self.model, self.optimizer, self.scheduler, self.state)


@torch.no_grad()
def validation_metrics(model: QAModel, task: Task, batch_size: int) -> tuple[dict[str, float], dict[str, list]]:
    """Score the task's validation examples: each block's mean loss and the task's metrics (named <metric>_<block>
    when there are several blocks), and "loss", the mean of the block losses. Also returns every example's loss per
    block, for paired comparisons between models scored on the same examples."""
    model.eval()
    results, example_losses = {}, {}
    for block, examples in task.val_sets.items():
        batches, logits, losses = [], [], []
        for start in range(0, len(examples), batch_size):
            batch = task.batch(examples[start:start + batch_size])
            batch_logits = batch.logits(model)
            losses.append(task.loss(model, batch_logits, batch, reduction="none").float().cpu())
            batches.append(batch)
            logits.append(batch_logits.cpu())
        losses = torch.cat(losses)
        metrics = task.metrics(model, torch.cat(logits), Batch.concat(batches))
        metrics = {"loss": float(losses.mean()), **metrics}
        results.update({f"{name}_{block}" if block else name: value for name, value in metrics.items()})
        example_losses[block] = losses.tolist()
    model.train()
    if "loss" not in results:
        results = {"loss": sum(results[f"loss_{block}"] for block in task.val_sets) / len(task.val_sets), **results}
    return results, example_losses


def with_resumed_config(cfg: DictConfig) -> DictConfig:
    """Swap in the resumed run's saved config when +resume is set, applying this command's dotted overrides."""
    resume = cfg.get("resume")
    if resume is None:
        return cfg
    saved = load_run_config(resume)

    # Apply this command's overrides, which may change settings but not swap config groups
    overrides = [override for override in HydraConfig.get().overrides.task if not override.startswith("+resume=")]
    for override in overrides:
        key = override.split("=", 1)[0]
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
    cfg = with_resumed_config(cfg)
    fields = {"model": cfg.run_name, "dataset": "countries", "task": cfg.task.name, "head": cfg.task.head,
              "backbone": cfg.backbone.name, "seed": cfg.seed, "split": OmegaConf.to_container(cfg.split),
              "max_steps": cfg.optim.max_steps}
    run_experiment(cfg, "train", fields, [cfg.task.name, cfg.task.head, cfg.backbone.name], train)


if __name__ == "__main__":
    main()
