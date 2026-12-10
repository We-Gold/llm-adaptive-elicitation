import json
import random
from dataclasses import asdict, dataclass
from typing import Protocol

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from experiments.bank import CountryBank
from experiments.common import RunContext, load_run_config, progress_range, run_experiment
from experiments.costs import METER, Cost
from experiments.elicitors import Elicitor, ExactElicitor, build_elicitor
from experiments.elicitors.base import History
from experiments.infogain import info_gain, posterior
from experiments.paper_metrics import paper_metrics
from experiments.settings import check_setting, setting_parts

# Clip predictions away from 0 and 1 before scoring, so one confident miss can't make the NLL infinite
PROBABILITY_CLIP = 1e-6

# Per-step cost columns of metrics.csv: the mean per trial of the LLM work and time spent choosing the question
# (select_*) and predicting the targets (target_*) at that step
COST_COLUMNS = [f"{part}_{measure}" for part in ("select", "target") for measure in ("passes", "padded_tokens", "s")]


@dataclass
class SelectionState:
    """What a question selector may look at when choosing the next question."""

    elicitor: Elicitor
    exact: ExactElicitor
    history: History
    candidates: list[int]
    targets: list[int]
    rng: random.Random


class QuestionSelector(Protocol):
    """A rule that picks the next question of a game."""

    def __call__(self, state: SelectionState) -> int:
        """Choose the next question, returning its index in state.candidates."""


def random_choice(state: SelectionState) -> int:
    """Choose a candidate uniformly at random."""
    return state.rng.randrange(len(state.candidates))


def model_choice(state: SelectionState) -> int:
    """Choose the candidate the elicitor expects to be most informative, by its rule."""
    return int(torch.argmax(state.elicitor.scores(state.history, state.candidates, state.targets)))


def exact_choice(state: SelectionState) -> int:
    """Choose the candidate that is most informative about the country under the dataset's own answers."""
    return int(torch.argmax(state.exact.scores(state.history, state.candidates, state.targets)))


# Who picks the questions in a game
CHOOSERS: dict[str, QuestionSelector] = {"model": model_choice, "random": random_choice, "exact": exact_choice}


@dataclass
class StepRecord:
    """The state of one trial after n_selected questions."""

    n_selected: int
    n_consistent: int                # countries matching every answer so far
    truth: list[int]                 # the hidden country's answers to the targets
    true_logp: float | None = None   # log P(hidden country) under the elicitor's posterior
    true_rank: float | None = None   # hidden country's rank under the posterior (1 = top, ties averaged)
    p_yes: list | None = None        # the elicitor's P(yes) for each target
    asked: int | None = None         # the question chosen next
    exact_ig: float | None = None    # exact information gain of the question chosen next, without the model's beliefs

    # LLM work and time spent choosing the next question
    select_passes: int = 0
    select_padded_tokens: int = 0
    select_s: float = 0.0

    # LLM work and time spent predicting the targets at this step
    target_passes: int = 0
    target_padded_tokens: int = 0
    target_s: float = 0.0


@dataclass
class Game:
    """The fixed parts of a game: the answers, the elicitor under test, the exact elicitor, and how many questions
    each trial asks."""

    bank: CountryBank
    elicitor: Elicitor
    exact: ExactElicitor
    trial_length: int


def tie_aware_rank(scores: torch.Tensor, index: int) -> float:
    """Rank one entry among scores (1 = highest), giving tied entries the average of their ranks."""

    n_higher = int((scores > scores[index]).sum())
    n_tied = int((scores == scores[index]).sum())

    return n_higher + (n_tied + 1) / 2


def record_step(game: Game, country: int, history: History, targets: list[int], truth: list[int]) -> StepRecord:
    """Record how many countries still fit the answers, and what the elicitor believes about the hidden one, and
    return the record."""

    consistent = posterior(game.bank.answers, history) > 0
    record = StepRecord(n_selected=len(history), n_consistent=int(consistent.sum()), truth=truth)

    # Locate the hidden country in the elicitor's posterior
    if game.elicitor.has_posterior:
        log_probs = game.elicitor.log_posterior(history)
        record.true_logp = float(log_probs[country])
        record.true_rank = tie_aware_rank(log_probs, country)

    # Record the elicitor's predictions for the targets
    if game.elicitor.predicts_answers:
        with METER.measure() as cost:
            record.p_yes = game.elicitor.p_yes(history, targets).tolist()
        record.target_passes, record.target_padded_tokens, record.target_s = cost.passes, cost.padded_tokens, cost.seconds

    return record


def play_trial(game: Game, select: QuestionSelector, country: int, candidates: list[int], targets: list[int],
               rng: random.Random) -> list[StepRecord]:
    """Ask the hidden country trial_length questions chosen by select, and return the record of the game before
    each one and after the last."""

    history, candidates, records = [], list(candidates), []
    truth = [int(game.bank.answers[country, target]) for target in targets]

    # Play until trial_length questions are asked or the candidates run out, recording each step
    for _ in range(game.trial_length + 1):
        # Record the game so far
        record = record_step(game, country, history, targets, truth)
        records.append(record)

        # Stop after the last question, or once the candidates run out
        if len(history) == game.trial_length or not candidates:
            break

        # Ask the chosen question and add the hidden country's answer to the history
        state = SelectionState(game.elicitor, game.exact, history, candidates, targets, rng)
        with METER.measure() as cost:
            choice = select(state)
        record.select_passes, record.select_padded_tokens, record.select_s = cost.passes, cost.padded_tokens, cost.seconds

        # Score the chosen question by its exact information gain
        question = candidates.pop(choice)
        record.asked = question
        record.exact_ig = float(info_gain(posterior(game.exact.p_yes_matrix, history),
                                           game.exact.p_yes_matrix[:, [question]])[0])
        history.append((question, int(game.bank.answers[country, question])))

    return records


def summarize(records: list[dict]) -> pd.DataFrame:
    """Pool the trials into one row per chooser and number of questions asked, and return that table."""

    metrics = paper_metrics()
    rows = []

    # Summarize each chooser's games at each number of questions asked
    for (chooser, n_selected), group in pd.DataFrame(records).groupby(["chooser", "n_selected"], sort=False):
        row = {"chooser": chooser, "n_selected": n_selected, "n_trials": len(group),
               "n_consistent": group.n_consistent.mean(), "identified": (group.n_consistent == 1).mean()}

        # Average the selection quality and the hidden country's standing in the posterior
        if group.exact_ig.notna().any():
            row["exact_ig"] = group.exact_ig.mean()

        # Add the true country's standing when the posterior ranks it
        if group.true_rank.notna().any():
            row.update(true_rank=group.true_rank.mean(), top1=(group.true_rank == 1).mean(),
                       top5=(group.true_rank <= 5).mean(), true_logp=group.true_logp.mean())

        # Score the target predictions with the shared metrics, as [Yes, No] probabilities
        if group.p_yes.notna().all():
            p_yes = np.clip(np.concatenate(group.p_yes.to_list()), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
            probs = np.stack([p_yes, 1 - p_yes], 1)
            labels = 1 - np.concatenate(group.truth.to_list())   # index of the true answer: 0 Yes, 1 No
            row.update(accuracy=metrics.accuracy(probs, labels), nll=metrics.nll(probs, labels),
                       brier=metrics.brier(probs, labels), ece=metrics.ece(probs, labels),
                       ece2=metrics.ece(probs, labels, p=2))

        # Average the cost of this step per trial
        row.update({column: group[column].mean() for column in COST_COLUMNS})
        rows.append(row)

    return pd.DataFrame(rows)


def trial_questions(bank: CountryBank, country: int, questions: list[int], max_questions: int | None,
                    rng: random.Random) -> list[int]:
    """Return the questions a trial can use (as candidates and targets): the country's known ones among the eval
    questions, capped at max_questions by a random subset, so every setting offers about the same number to choose
    from."""

    known = bank.known_questions(country, questions)

    # Cap the questions at a random subset of max_questions
    if max_questions is not None and len(known) > max_questions:
        known = sorted(rng.sample(known, max_questions))

    return known


def model_fields(cfg: DictConfig) -> dict:
    """Describe the model under test: check it trained on this run's split, and return its approach, format and
    backbone (none for exact)."""

    # Describe the exact elicitor, which has no model
    if cfg.model_run is None:
        return {"approach": "exact", "format": None, "backbone": None}

    model_cfg = load_run_config(cfg.model_run)

    # Reject a model trained on another split
    if OmegaConf.to_container(model_cfg.split) != OmegaConf.to_container(cfg.split, resolve=True):
        raise ValueError(f"{cfg.model_run} trained on split {OmegaConf.to_container(model_cfg.split)}, not this "
                         f"run's {OmegaConf.to_container(cfg.split, resolve=True)}")

    return {"approach": model_cfg.approach.name, "format": model_cfg.approach.format,
            "backbone": model_cfg.backbone.name}


def setup_game(cfg: DictConfig, device: str) -> tuple[Game, list[int], list[int]]:
    """Build the game in the run's setting, and return it, the questions it uses and the countries it can hide."""

    # Find the setting's questions and countries
    bank = CountryBank.load()
    check_setting(cfg.setting, cfg.split.unit)
    countries_part, questions_part = setting_parts(cfg.setting, cfg.eval_split)
    questions = bank.split(**cfg.split)[questions_part]
    countries = bank.split_countries(**cfg.split)[countries_part]

    # Prepare the elicitor under test, from its checkpoint for the setting, and the exact elicitor that scores
    # every chooser's questions
    elicitor = build_elicitor(model_fields(cfg)["approach"], cfg.rule, cfg.model_run, f"best_{cfg.setting}", cfg.batch_size,
                              device)
    elicitor.setup(bank, questions)
    exact = ExactElicitor()
    exact.setup(bank, questions)

    return Game(bank, elicitor, exact, cfg.get("trial_length", 0)), questions, list(countries)


def evaluate(run: RunContext) -> pd.DataFrame:
    """Play n_trials games with every chooser on the same trials, write results.jsonl and metrics.csv, record the
    costs in run_info.json, and return the summary table."""

    cfg = run.cfg
    unknown = set(cfg.choosers) - CHOOSERS.keys()

    # Reject unknown choosers
    if unknown:
        raise ValueError(f"unknown choosers {unknown}; choose from {list(CHOOSERS)}")

    with METER.measure() as setup_cost:
        game, questions, countries = setup_game(cfg, run.device)

    # Visit the setting's countries in a seeded order
    rng = random.Random(cfg.seed)
    rng.shuffle(countries)

    records, chooser_costs = [], {chooser: Cost() for chooser in cfg.choosers}

    # Draw each trial's country, targets and candidates, then play it with every chooser
    for trial in progress_range(run.run_dir, cfg.n_trials):
        country = countries[trial % len(countries)]
        known = trial_questions(game.bank, country, questions, cfg.max_questions, rng)
        targets = rng.sample(known, cfg.n_targets)
        candidates = [question for question in known if question not in targets]
        trial_seed = rng.random()

        # Play the trial with each chooser, timing it
        for chooser in cfg.choosers:
            with METER.measure() as cost:
                steps = play_trial(game, CHOOSERS[chooser], country, candidates, targets, random.Random(trial_seed))
            chooser_costs[chooser] += cost
            iso3 = game.bank.countries.index[country]
            records += [{"trial": trial, "chooser": chooser, "country": iso3, **asdict(step)} for step in steps]

    # Save every step, and the summary table
    with open(run.run_dir / "results.jsonl", "w") as f:
        # Write one JSON line per step
        for record in records:
            f.write(json.dumps(record) + "\n")

    table = summarize(records)
    table.to_csv(run.run_dir / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.drop(columns=COST_COLUMNS).round(3).to_string(index=False))

    # Record what the run cost, and print it per chooser
    costs = run_costs(records, setup_cost, chooser_costs, game.elicitor.setup_cost, cfg.n_trials)

    # Record the costs in run_info.json when the run keeps one
    if run.log is not None:
        run.log.info["costs"] = costs

    print(pd.DataFrame(costs["choosers"]).T.to_string())

    return table


def run_costs(records: list[dict], setup: Cost, choosers: dict[str, Cost], elicitor_setup: dict | None,
              n_trials: int) -> dict:
    """Summarize a play run's cost for run_info.json: return setup (model load, plus explicit's table), the whole
    game, and each chooser's total, split into choosing questions (select_*) and predicting targets (target_*)."""

    frame = pd.DataFrame(records)
    by_chooser = {}

    # Total each chooser's cost, and its steps' select and target costs
    for chooser, cost in choosers.items():
        steps = frame[frame.chooser == chooser]
        by_chooser[chooser] = {"passes": cost.passes, "padded_tokens": cost.padded_tokens,
                             "seconds": round(cost.seconds, 3), "s_per_trial": round(cost.seconds / n_trials, 4),
                             **{column: round(float(steps[column].sum()), 3) for column in COST_COLUMNS}}

    costs = {"setup": setup.as_dict(), "game": sum(choosers.values(), Cost()).as_dict(), "choosers": by_chooser}

    # Add the elicitor's setup cost when it has one
    if elicitor_setup is not None:
        costs["elicitor_setup"] = elicitor_setup

    return costs


def eval_fields(cfg: DictConfig) -> dict:
    """Return what run_info.json records about a play or context run."""
    return {**model_fields(cfg), "rule": cfg.rule, "setting": cfg.setting, "eval_split": cfg.eval_split,
            "model_run": cfg.model_run, "dataset": "countries", "n_trials": cfg.n_trials, "seed": cfg.seed,
            "split": OmegaConf.to_container(cfg.split, resolve=True), "max_questions": cfg.max_questions}


@hydra.main(version_base=None, config_path="../conf", config_name="play")
def main(cfg: DictConfig) -> None:
    """Play the games of one run, set up by the play config."""

    fields = eval_fields(cfg) | {"choosers": list(cfg.choosers), "trial_length": cfg.trial_length}
    run_experiment(cfg, "play", fields, [fields["approach"], cfg.rule, cfg.setting], evaluate)


if __name__ == "__main__":
    main()
