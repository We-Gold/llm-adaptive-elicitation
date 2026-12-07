import json
import random
from dataclasses import asdict, dataclass
from typing import Protocol

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import trange

from experiments.bank import CountryBank
from experiments.common import RunContext, run_experiment
from experiments.costs import METER, Cost
from experiments.elicitors import Elicitor, OracleElicitor
from experiments.elicitors.base import History
from experiments.infogain import info_gain, posterior
from experiments.paper_metrics import paper_metrics

# Clip predictions away from 0 and 1 before scoring, so one confident miss can't make the NLL infinite
PROBABILITY_CLIP = 1e-6

# Per-step cost columns of metrics.csv: the mean per trial of the LLM work and time spent choosing the question
# (select_*) and predicting the targets (target_*) at that step
COST_COLUMNS = [f"{part}_{measure}" for part in ("select", "target") for measure in ("passes", "padded_tokens", "s")]


@dataclass
class SelectionState:
    """What a question selector may look at when choosing the next question."""
    elicitor: Elicitor
    oracle: OracleElicitor
    history: History
    candidates: list[int]
    targets: list[int]
    rng: random.Random


class QuestionSelector(Protocol):
    def __call__(self, state: SelectionState) -> int:
        """Choose the next question, returning its index in state.candidates."""


def random_choice(state: SelectionState) -> int:
    """Choose a candidate uniformly at random."""
    return state.rng.randrange(len(state.candidates))


def model_ig(state: SelectionState) -> int:
    """Choose the candidate the elicitor expects to be most informative."""
    return int(torch.argmax(state.elicitor.scores(state.history, state.candidates, state.targets)))


def oracle_ig(state: SelectionState) -> int:
    """Choose the candidate that is most informative under the dataset's own answers."""
    return int(torch.argmax(state.oracle.scores(state.history, state.candidates, state.targets)))


METHODS: dict[str, QuestionSelector] = {"random": random_choice, "model_ig": model_ig, "oracle_ig": oracle_ig}


@dataclass
class StepRecord:
    """The state of one trial after n_selected questions."""
    n_selected: int
    n_consistent: int                # countries matching every answer so far
    truth: list[int]                 # the hidden country's answers to the targets
    true_logp: float | None = None   # log P(hidden country) under the elicitor's posterior
    true_rank: float | None = None   # its rank there (1 = top; ties share the average rank)
    p_yes: list | None = None        # the elicitor's P(yes) for each target
    asked: int | None = None         # the question chosen next
    oracle_ig: float | None = None   # its exact information gain: selection quality without the model's beliefs
    select_passes: int = 0           # LLM work and time spent choosing that question
    select_padded_tokens: int = 0
    select_s: float = 0.0
    target_passes: int = 0           # LLM work and time spent predicting the targets at this step
    target_padded_tokens: int = 0
    target_s: float = 0.0


@dataclass
class Game:
    bank: CountryBank
    elicitor: Elicitor
    oracle: OracleElicitor
    trial_length: int


def tie_aware_rank(scores: torch.Tensor, index: int) -> float:
    """Rank one entry among scores (1 = highest), giving tied entries the average of their ranks."""
    n_higher = int((scores > scores[index]).sum())
    n_tied = int((scores == scores[index]).sum())
    return n_higher + (n_tied + 1) / 2


def record_step(game: Game, country: int, history: History, targets: list[int], truth: list[int]) -> StepRecord:
    """Record how many countries still fit the answers, and what the elicitor believes about the hidden one."""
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
    """Ask the hidden country trial_length questions chosen by select, recording the game before each one."""
    history, candidates, records = [], list(candidates), []
    truth = [int(game.bank.answers[country, target]) for target in targets]
    for _ in range(game.trial_length + 1):
        record = record_step(game, country, history, targets, truth)
        records.append(record)
        if len(history) == game.trial_length or not candidates:
            break

        # Ask the chosen question and add the hidden country's answer to the history
        state = SelectionState(game.elicitor, game.oracle, history, candidates, targets, rng)
        with METER.measure() as cost:
            choice = select(state)
        record.select_passes, record.select_padded_tokens, record.select_s = cost.passes, cost.padded_tokens, cost.seconds
        question = candidates.pop(choice)
        record.asked = question
        record.oracle_ig = float(info_gain(posterior(game.oracle.p_yes_matrix, history),
                                           game.oracle.p_yes_matrix[:, [question]])[0])
        history.append((question, int(game.bank.answers[country, question])))
    return records


def summarize(records: list[dict]) -> pd.DataFrame:
    """Pool the trials into one row per method and number of questions asked."""
    metrics = paper_metrics()
    rows = []
    for (method, n_selected), group in pd.DataFrame(records).groupby(["method", "n_selected"], sort=False):
        row = {"method": method, "n_selected": n_selected, "n_trials": len(group),
               "n_consistent": group.n_consistent.mean(), "identified": (group.n_consistent == 1).mean()}

        # Average the selection quality and the hidden country's standing in the posterior
        if group.oracle_ig.notna().any():
            row["oracle_ig"] = group.oracle_ig.mean()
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
    """The questions a trial can use (as candidates and targets): the country's known ones among the eval questions,
    capped at max_questions by a random subset, so every setting offers about the same number to choose from."""
    known = bank.known_questions(country, questions)
    if max_questions is not None and len(known) > max_questions:
        known = sorted(rng.sample(known, max_questions))
    return known


def setup_game(cfg: DictConfig, device: str) -> tuple[Game, list[int]]:
    """Build the game over the eval split's questions, returning it and those questions."""
    bank = CountryBank.load()
    questions = bank.split(**cfg.split)[cfg.eval_questions]

    # Prepare the elicitor under test, and the oracle that scores every method's choices
    elicitor = instantiate(cfg.elicitor, device=device)
    elicitor.setup(bank, questions)
    oracle = OracleElicitor()
    oracle.setup(bank, questions)
    return Game(bank, elicitor, oracle, cfg.get("trial_length", 0)), questions


def evaluate(run: RunContext) -> pd.DataFrame:
    """Play n_trials games with every method on the same trials, writing results.jsonl and metrics.csv."""
    cfg = run.cfg
    unknown = set(cfg.methods) - METHODS.keys()
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(METHODS)}")
    with METER.measure() as setup_cost:
        game, questions = setup_game(cfg, run.device)

    # Visit the eval split's countries (all of them unless the split holds out countries) in a seeded order
    rng = random.Random(cfg.seed)
    countries = list(game.bank.split_countries(**cfg.split)[cfg.eval_countries])
    rng.shuffle(countries)

    # Play each trial with every method, on the same targets and candidates
    records, method_costs = [], {method: Cost() for method in cfg.methods}
    for trial in trange(cfg.n_trials):
        country = countries[trial % len(countries)]
        known = trial_questions(game.bank, country, questions, cfg.get("max_questions"), rng)
        targets = rng.sample(known, cfg.n_targets)
        candidates = [question for question in known if question not in targets]
        trial_seed = rng.random()
        for method in cfg.methods:
            with METER.measure() as cost:
                steps = play_trial(game, METHODS[method], country, candidates, targets, random.Random(trial_seed))
            method_costs[method] += cost
            iso3 = game.bank.countries.index[country]
            records += [{"trial": trial, "method": method, "country": iso3, **asdict(step)} for step in steps]

    # Save every step, and the summary table
    with open(run.run_dir / "results.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    table = summarize(records)
    table.to_csv(run.run_dir / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.drop(columns=COST_COLUMNS).round(3).to_string(index=False))

    # Record what the run cost, and print it per method
    costs = run_costs(records, setup_cost, method_costs, game.elicitor.setup_cost, cfg.n_trials)
    if run.log is not None:
        run.log.info["costs"] = costs
    print(pd.DataFrame(costs["methods"]).T.to_string())
    return table


def run_costs(records: list[dict], setup: Cost, methods: dict[str, Cost], elicitor_setup: dict | None,
              n_trials: int) -> dict:
    """Summarize a play run's cost for run_info.json: setup (model load, plus explicit's table), the whole game,
    and each method's total, split into choosing questions (select_*) and predicting targets (target_*)."""
    frame = pd.DataFrame(records)
    by_method = {}
    for method, cost in methods.items():
        steps = frame[frame.method == method]
        by_method[method] = {"passes": cost.passes, "padded_tokens": cost.padded_tokens,
                             "seconds": round(cost.seconds, 3), "s_per_trial": round(cost.seconds / n_trials, 4),
                             **{column: round(float(steps[column].sum()), 3) for column in COST_COLUMNS}}
    costs = {"setup": setup.as_dict(), "game": sum(methods.values(), Cost()).as_dict(), "methods": by_method}
    if elicitor_setup is not None:
        costs["elicitor_setup"] = elicitor_setup
    return costs


@hydra.main(version_base=None, config_path="../conf", config_name="play")
def main(cfg: DictConfig) -> None:
    fields = {"model": cfg.elicitor.name, "dataset": "countries", "methods": list(cfg.methods),
              "n_trials": cfg.n_trials, "seed": cfg.seed, "trial_length": cfg.trial_length,
              "split": OmegaConf.to_container(cfg.split), "eval_split": cfg.eval_split,
              "eval_countries": cfg.eval_countries, "eval_questions": cfg.eval_questions,
              "max_questions": cfg.get("max_questions")}
    run_experiment(cfg, "play", fields, [cfg.elicitor.name, *cfg.methods], evaluate)


if __name__ == "__main__":
    main()
