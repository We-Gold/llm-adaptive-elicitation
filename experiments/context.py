import json
import random
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from experiments.common import RunContext, progress_range, run_experiment
from experiments.costs import METER
from experiments.elicitors.base import History
from experiments.infogain import posterior
from experiments.paper_metrics import paper_metrics
from experiments.play import PROBABILITY_CLIP, Game, eval_fields, setup_game, trial_questions
from experiments.results import MIN_BEST_IG, ig_ratio

CONTEXT_POLICIES = ("random", "exact")


def build_context(game: Game, country: int, pool: list[int], length: int, policy: str,
                  rng: random.Random) -> History:
    """Answer length questions from pool for the hidden country, chosen at random or by exact-greedy IG, and return
    them as a history."""

    history, pool = [], list(pool)

    # Ask questions from the pool until the context is full or the pool runs out
    for _ in range(min(length, len(pool))):
        # Pick a random question, or the one with the highest exact IG
        if policy == "random":
            choice = rng.randrange(len(pool))
        else:
            choice = int(torch.argmax(game.exact.scores(history, pool, [])))

        question = pool.pop(choice)
        history.append((question, int(game.bank.answers[country, question])))

    return history


def rank_correlation(estimate: np.ndarray, exact: np.ndarray) -> float:
    """Measure how well the elicitor's scores rank the questions by the Spearman correlation with the exact IG.
    Return NaN when the exact IG is constant (nothing left to rank), 0 when only the estimate is (it ranks nothing)."""

    # Leave the correlation undefined when there is nothing to rank
    if np.ptp(exact) == 0:
        return float("nan")

    # Give no credit to an estimate that ranks nothing
    if np.ptp(estimate) == 0:
        return 0.0

    return float(pd.Series(estimate).corr(pd.Series(exact), method="spearman"))


def score_state(game: Game, country: int, history: History, candidates: list[int], targets: list[int]) -> dict:
    """Score the elicitor at one context: return its choice and ranking against the exact IG, and its target
    predictions."""

    # Score the candidates exactly and by the elicitor, timing the elicitor
    exact = game.exact.scores(history, candidates, targets).numpy()
    with METER.measure() as cost:
        estimate = game.elicitor.scores(history, candidates, targets).float().numpy()

    # Compare the elicitor's choice and ranking with the exact IG
    choice = int(np.argmax(estimate))
    record = {"n_context": len(history), "n_candidates": len(candidates),
              "n_consistent": int((posterior(game.bank.answers, history) > 0).sum()),
              "chosen_ig": float(exact[choice]), "best_ig": float(exact.max()), "random_ig": float(exact.mean()),
              "top1": bool(exact[choice] >= exact.max()), "spearman": rank_correlation(estimate, exact),
              "select_passes": cost.passes, "select_s": cost.seconds}

    # Predict the targets, if the elicitor can
    if game.elicitor.predicts_answers:
        record["p_yes"] = game.elicitor.p_yes(history, targets).tolist()
        record["truth"] = [int(game.bank.answers[country, target]) for target in targets]

    return record


def summarize(records: list[dict]) -> pd.DataFrame:
    """Pool the trials into one row per context length, and return that table."""

    metrics = paper_metrics()
    frame = pd.DataFrame(records)
    rows = []

    # Summarize each context length over its trials
    for n_context, group in frame.groupby("n_context"):
        # Average the choice quality over the trials at this length
        informative = group[group.best_ig > MIN_BEST_IG]
        row = {"n_context": n_context, "n_trials": len(group),
               "n_consistent": group.n_consistent.mean(),
               "chosen_ig": group.chosen_ig.mean(), "best_ig": group.best_ig.mean(), "random_ig": group.random_ig.mean(),
               "regret": (group.best_ig - group.chosen_ig).mean(),
               # Measure the share of the best question's IG the choice gets, and what a random choice would get,
               # pooled over trials as experiments/results.py does
               "ig_ratio": ig_ratio(informative.chosen_ig, informative.best_ig),
               "random_ratio": ig_ratio(informative.random_ig, informative.best_ig),
               # Score the ranking only where some question is better than another (spearman is NaN elsewhere)
               "top1": informative.top1.mean(), "spearman": group.spearman.mean(),
               "select_passes": group.select_passes.mean(), "select_s": group.select_s.mean()}

        # Score the target predictions with the shared metrics, as [Yes, No] probabilities
        if "p_yes" in group and group.p_yes.notna().all():
            p_yes = np.clip(np.concatenate(group.p_yes.to_list()), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
            probs = np.stack([p_yes, 1 - p_yes], 1)
            labels = 1 - np.concatenate(group.truth.to_list())   # index of the true answer: 0 Yes, 1 No
            row.update(accuracy=metrics.accuracy(probs, labels), nll=metrics.nll(probs, labels),
                       brier=metrics.brier(probs, labels))

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate(run: RunContext) -> pd.DataFrame:
    """Score the elicitor at every context length on n_trials trials, write results.jsonl and metrics.csv, and
    return the summary table."""

    cfg = run.cfg

    # Reject unknown context policies
    if cfg.context_policy not in CONTEXT_POLICIES:
        raise ValueError(f"context_policy must be one of {CONTEXT_POLICIES}, not {cfg.context_policy!r}")

    lengths = sorted(set(cfg.context_lengths))
    game, questions, countries = setup_game(cfg, run.device)

    # Visit the setting's countries in a seeded order
    rng = random.Random(cfg.seed)
    rng.shuffle(countries)

    records = []

    # Score each trial's context at every length
    for trial in progress_range(run.run_dir, cfg.n_trials):
        country = countries[trial % len(countries)]
        known = trial_questions(game.bank, country, questions, cfg.max_questions, rng)
        targets = rng.sample(known, cfg.n_targets)
        pool = [question for question in known if question not in targets]

        # Build one context per trial and score its prefixes, so longer contexts extend shorter ones
        context = build_context(game, country, pool, lengths[-1], cfg.context_policy, random.Random(rng.random()))

        # Score the context's prefix of each length
        for length in lengths:
            # Stop at lengths the context can't reach, when the pool ran out
            if length > len(context):
                break

            history = context[:length]
            asked = {question for question, _ in history}
            candidates = [question for question in pool if question not in asked]
            record = score_state(game, country, history, candidates, targets)
            records.append({"trial": trial, "country": game.bank.countries.index[country], **record})

    # Save every state, and the summary table
    with open(run.run_dir / "results.jsonl", "w") as f:
        # Write one JSON line per state
        for record in records:
            f.write(json.dumps(record) + "\n")

    table = summarize(records)
    table.to_csv(run.run_dir / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(3).to_string(index=False))

    return table


def resummarize(run_dir: str) -> pd.DataFrame:
    """Rebuild a run's metrics.csv from its results.jsonl, e.g. after changing summarize, and return the table."""

    records = pd.read_json(Path(run_dir) / "results.jsonl", lines=True).to_dict("records")
    table = summarize(records)
    table.to_csv(Path(run_dir) / "metrics.csv", index=False)

    return table


@hydra.main(version_base=None, config_path="../conf", config_name="context")
def main(cfg: DictConfig) -> None:
    """Score the elicitor over context lengths for one run, set up by the context config."""

    fields = eval_fields(cfg) | {"context_lengths": list(cfg.context_lengths), "context_policy": cfg.context_policy}
    run_experiment(cfg, "context", fields, [fields["approach"], cfg.rule, cfg.setting], evaluate,
                   step_col="n_context")


if __name__ == "__main__":
    main()
