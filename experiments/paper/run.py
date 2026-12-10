import json
import random
from dataclasses import dataclass
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.utils import get_method, instantiate
from omegaconf import DictConfig
from tqdm import trange

from dataset.common import TextDataClass
from eval.info_gain import QuestionEmbedder
from experiments.common import RunContext, run_experiment
from experiments.paper.env import QidEnv
from experiments.paper.models import ElicitationModel, Trial, answer_tokens
from experiments.paper_metrics import paper_metrics
from experiments.paths import resolve
from experiments.paper.selectors import SELECTORS, PaperSelection


@dataclass
class PaperEval:
    """Everything a trial needs besides the method: the model, environment and answer tokens."""
    cfg: DictConfig
    model: ElicitationModel
    dataset: TextDataClass
    env: QidEnv
    options: torch.Tensor                # token id of each answer option
    embedder: QuestionEmbedder | None    # only set for method similarity


@dataclass
class DrawnTrial:
    """One trial drawn from the environment, shared by every method."""
    context: torch.Tensor     # tokens of the first, randomly asked Q/A pair
    designs: torch.Tensor     # candidate Q/A pairs
    design_qids: list[int]
    targets: torch.Tensor     # target Q/A pairs
    first: tuple[int, str]    # (qid, answer) of the first question
    correct: list[int]        # index of each target's true answer


def load_data(dataset_cfg: DictConfig) -> dict:
    """Load and return the dataset's Q/A text JSON, building it first if it's missing and has a builder."""

    path = Path(resolve(dataset_cfg.file))

    # Build the dataset when its file is missing
    if not path.exists():
        # Fail when there is no builder to make it
        if not dataset_cfg.build:
            raise FileNotFoundError(f"{path} not found; see docs/baseline.md for how to build it")

        get_method(dataset_cfg.build)()

    with open(path) as f:
        return json.load(f)


def save(results: dict, run_dir: Path) -> None:
    """Write the results so far to results.json."""
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f)


def answer_of(sequence: torch.Tensor, answer_token: int, options: torch.Tensor) -> int:
    """Find the answer in a Q/A token sequence, and return its index into options."""

    # Take the token right after <Answer>
    sequence = sequence.flatten()
    token = sequence[(sequence == answer_token).nonzero()[0] + 1]

    return int((options == token).nonzero()[0])


def setup_eval(cfg: DictConfig, device: str) -> PaperEval:
    """Load the model, wrap the dataset in an environment that draws trials, and return them as a PaperEval."""

    # Load the model and the environment over its tokenized dataset
    model = instantiate(cfg.model, device=device)
    dataset = TextDataClass(load_data(cfg.dataset), model.tokenizer)
    env = QidEnv(dataset, cfg.n_targets, cfg.n_designs, cfg.dataset.split, proportion=cfg.proportion)

    # Load the question embedder only when method similarity needs it
    embedder = QuestionEmbedder(model.tokenizer, dataset.answer_token, device) if "similarity" in cfg.methods else None

    return PaperEval(cfg, model, dataset, env, answer_tokens(model.tokenizer, cfg.dataset.answers), embedder)


def draw_trial(paper_eval: PaperEval) -> DrawnTrial:
    """Draw the next trial from the environment, read off its first answer and the targets' answers, and return it."""

    env, answer_token, options = paper_eval.env, paper_eval.dataset.answer_token, paper_eval.options
    context, designs, targets, _ = env.reset()

    # Read the first question's answer and each target's true answer
    first = (env.first_qid, paper_eval.cfg.dataset.answers[answer_of(context, answer_token, options)])
    correct = [answer_of(row, answer_token, options) for row in targets]

    return DrawnTrial(context, designs, env.design_idx.copy(), targets, first, correct)


def run_method(paper_eval: PaperEval, method: str, drawn: DrawnTrial) -> dict:
    """Run one method on one trial: predict the targets, then ask, trial_length times; return the results record."""

    cfg, env, model, dataset = paper_eval.cfg, paper_eval.env, paper_eval.model, paper_eval.dataset

    # Start every method from the same drawn trial
    env.design_idx, env.designs = drawn.design_qids.copy(), drawn.designs.clone()
    trial = Trial(context=drawn.context.clone(), designs=drawn.designs.clone(), targets=drawn.targets,
                  asked=[drawn.first], candidates=env.design_idx.copy(), target_qids=list(env.target_idx),
                  answers=list(cfg.dataset.answers), answer_token=dataset.answer_token,
                  answer_tokens=paper_eval.options, dataset=dataset, step=0, trial_length=cfg.trial_length)

    record, asked_qids, scores = {}, [], {}

    # Alternate predicting the targets and asking a candidate
    for step in range(cfg.trial_length):
        # Predict the targets from what has been asked so far
        trial.step = step
        record[step] = model.predict(trial).cpu().tolist()

        # Stop after the last prediction, with nothing left to ask
        if step == cfg.trial_length - 1:
            break

        # Choose a candidate, recording its scores when the method gives them
        action, step_scores = SELECTORS[method](PaperSelection(model, trial, env, paper_eval.embedder))

        # Record the candidate scores when the method gives them
        if step_scores is not None:
            scores[step] = {"QID": env.design_idx.copy(), "Score": step_scores.cpu().tolist()}

        # Add the chosen candidate's true answer to the context
        answer = cfg.dataset.answers[answer_of(trial.designs[action], dataset.answer_token, paper_eval.options)]
        trial.context, trial.designs, qid, _ = env.step(trial.context, action)
        trial.asked.append((qid, answer))
        trial.candidates = env.design_idx.copy()
        asked_qids.append(qid)

    # Name the results keys as reproduce/scripts/metrics.py expects, so it scores these files
    record.update({"Correct Answers": drawn.correct, "QID": asked_qids, "Scores": scores,
                   "TargetID": env.target_idx, "Trial Length": cfg.trial_length})

    return record


def evaluate(run: RunContext) -> pd.DataFrame:
    """Run every method on the same random trials, score the target predictions after each question, write
    results.json and metrics.csv to the run folder, and return the metrics table."""

    cfg = run.cfg
    unknown = set(cfg.methods) - SELECTORS.keys()

    # Reject methods that have no selector
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(SELECTORS)}")

    paper_eval = setup_eval(cfg, run.device)

    # Seed after loading the model, so a seed draws the same entities and questions whatever model is loaded
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    results = {method: [] for method in cfg.methods}

    # Run every method on each trial, saving partial results
    for trial_number in trange(cfg.n_trials):
        drawn = draw_trial(paper_eval)

        # Run every method on the same drawn trial
        for method in cfg.methods:
            results[method].append(run_method(paper_eval, method, drawn))

        # Save the partial results every save_every trials
        if (trial_number + 1) % cfg.save_every == 0:
            save(results, run.run_dir)

    # Score every prediction with the shared metrics
    save(results, run.run_dir)
    table = paper_metrics().table([run.run_dir / "results.json"])
    table.to_csv(run.run_dir / "metrics.csv", index=False)
    print(table.round(4).to_string(index=False))

    return table


@hydra.main(version_base=None, config_path="../../conf/paper", config_name="eval")
def main(cfg: DictConfig) -> None:
    """Run the trial-based eval as a tracked experiment, logging its model, dataset and methods."""

    fields = {"model": cfg.model.name, "dataset": cfg.dataset.name, "methods": list(cfg.methods),
              "n_trials": cfg.n_trials, "seed": cfg.seed, "proportion": cfg.proportion,
              "trial_length": cfg.trial_length}
    run_experiment(cfg, "eval", fields, [cfg.model.name, cfg.dataset.name, *cfg.methods], evaluate)


if __name__ == "__main__":
    main()
