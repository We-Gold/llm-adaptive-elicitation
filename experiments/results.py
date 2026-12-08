"""Read run folders and summarize them: the one place results are aggregated, so the exported CSVs, the markdown
reports (experiments/report.py) and the notebooks all show the same numbers.

    from experiments import results
    runs = results.find_runs("main")
    per_length, overall = results.context_summary(runs[0])

Every statistic is computed from a run's per-trial results.jsonl, with 95% percentile-bootstrap intervals from
resampling whole trials (every context length or question of a trial together), seeded so reruns give the same
numbers. It needs only pandas and PyYAML, so notebooks can use it without the experiment dependencies.
"""
import json
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.paths import ROOT

OUTPUTS = ROOT / "outputs"
N_BOOT = 2000
BOOT_SEED = 0
# A state whose best question gains less than this (nats) has nothing left to learn: leave it out of ig_ratio
MIN_BEST_IG = 1e-6
# Context runs are summarized by their mean over context lengths 0..SUMMARY_MAX_CONTEXT (the range tuning selects on)
SUMMARY_MAX_CONTEXT = 10
# Overrides that say where a run is, not how it was set up
IGNORED_OVERRIDES = ("experiment_name", "model_run", "hydra.")
# Choosers that pick questions without the model: their choices are the same in every run of an experiment
REFERENCE_CHOOSERS = ("random", "exact")


@dataclass
class Run:
    """One run folder under outputs/: what kind of run it was, its settings, and the files it wrote."""
    path: Path
    info: dict = field(repr=False)

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        path = Path(path)
        path = path if path.is_absolute() else ROOT / path
        return cls(path, json.loads((path / "run_info.json").read_text()))

    @property
    def kind(self) -> str:
        return self.info.get("kind", "")

    @property
    def done(self) -> bool:
        return self.info.get("status") == "done"

    @property
    def model(self) -> str:
        """The approach (train, play, context) or baseline model (eval)."""
        return self.info.get("approach") or self.info.get("model")

    @cached_property
    def cfg(self) -> dict:
        """The resolved config it ran with (Hydra's copy for runs from before config.yaml), or {} without one."""
        for path in (self.path / "config.yaml", self.path / ".hydra" / "config.yaml"):
            if path.exists():
                return yaml.safe_load(path.read_text())
        return {}

    @cached_property
    def model_run(self) -> "Run | None":
        """The training run whose model it uses, if it uses one and that folder is here."""
        run_dir = self.cfg.get("model_run") if self.kind in ("play", "context") else None
        if not run_dir or not (ROOT / run_dir / "run_info.json").exists():
            return None
        return Run.load(run_dir)

    @property
    def eval_split(self) -> str | None:
        """The question split scored, from the config for runs that predate recording it."""
        return self.info.get("eval_split") or (self.cfg.get("eval_split") if self.kind in ("play", "context") else None)

    @property
    def setting(self) -> str | None:
        """The setting a play / context run is scored in (new_questions, new_countries, new_both)."""
        return self.info.get("setting") if self.kind in ("play", "context") else None

    @property
    def checkpoint(self) -> str | None:
        """The checkpoint of its model it used (best_<setting>), for play / context runs with a model."""
        return f"best_{self.setting}" if self.model_run is not None else None

    @property
    def backbone(self) -> str | None:
        source = self if self.kind == "train" else self.model_run
        return source.info.get("backbone") if source else None

    @property
    def settings(self) -> dict:
        """Its Hydra overrides, after its model's training overrides, minus those that only say where it is."""
        overrides = (self.model_run.info.get("overrides", []) if self.model_run else []) + \
            self.info.get("overrides", [])
        settings = {}
        for override in overrides:
            key, _, value = override.partition("=")
            if not key.startswith(IGNORED_OVERRIDES):
                settings[key] = parse_value(value)
        return settings

    def read_trials(self) -> pd.DataFrame:
        return pd.read_json(self.path / "results.jsonl", lines=True)

    def read_metrics(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "metrics.csv")


def parse_value(text: str):
    """Read an override value as a number when it is one, so settings sort and plot as numbers."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return None if text == "null" else text


def find_runs(experiment: str, finished_only: bool = True) -> list[Run]:
    """Every run folder of an experiment, sorted by folder."""
    runs = [Run.load(path.parent) for path in sorted((OUTPUTS / experiment).rglob("run_info.json"))]
    return [run for run in runs if run.done or not finished_only]


# --- Bootstrap over trials ---

def _resample(n_trials: int) -> np.ndarray:
    """Indices of N_BOOT resamples of the trials, with replacement."""
    return np.random.default_rng(BOOT_SEED).integers(0, n_trials, (N_BOOT, n_trials))


def _interval(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 95% percentile interval of bootstrap samples along the first axis."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns stay NaN
        low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return low, high


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def ig_ratio(chosen: np.ndarray, best: np.ndarray, axis: int = 0) -> np.ndarray:
    """Share of the available information gain the chosen questions get: summed chosen IG over summed best IG.

    Pass only informative states (best IG above MIN_BEST_IG), or zero out the rest of both arrays.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(chosen, axis=axis) / np.sum(best, axis=axis)


# --- Context runs ---

def context_summary(run: Run, max_context: int = SUMMARY_MAX_CONTEXT) -> tuple[pd.DataFrame, dict]:
    """Summarize a context run: one row per context length, and the mean over lengths 0..max_context.

    ig_ratio pools the informative states at a length (summed chosen IG / summed best IG); random_ratio is the same
    for a random choice; spearman and top1 are means over trials. The overall dict averages each over the lengths.
    """
    trials = run.read_trials().drop_duplicates(["trial", "n_context"])
    lengths = sorted(trials.n_context.unique())

    def matrix(column):   # trial x context length
        return trials.pivot(index="trial", columns="n_context", values=column).reindex(columns=lengths).to_numpy(float)

    best = matrix("best_ig")
    informative = np.nan_to_num(best) > MIN_BEST_IG
    chosen, best, random_ig = (np.where(informative, matrix(c), 0.0) for c in ("chosen_ig", "best_ig", "random_ig"))
    spearman = matrix("spearman")
    top1 = np.where(informative, matrix("top1"), np.nan)

    # Point estimates per length, and the same on every resample of the trials
    idx = _resample(len(chosen))
    stats = {"ig_ratio": (ig_ratio(chosen, best), ig_ratio(chosen[idx], best[idx], axis=1)),
             "random_ratio": (ig_ratio(random_ig, best), ig_ratio(random_ig[idx], best[idx], axis=1)),
             "spearman": (_nanmean(spearman, 0), _nanmean(spearman[idx], 1))}

    table = pd.DataFrame({"n_context": lengths, "n_trials": (~np.isnan(matrix("best_ig"))).sum(0)})
    shown = np.array(lengths) <= max_context
    overall = {"max_context": max_context, "n_trials": len(chosen)}
    for name, (point, samples) in stats.items():
        table[name] = point
        table[f"{name}_lo"], table[f"{name}_hi"] = _interval(samples)
        overall[name] = _nanmean(point[shown], 0)
        overall[f"{name}_lo"], overall[f"{name}_hi"] = _interval(_nanmean(samples[:, shown], 1))
    table["top1"] = _nanmean(top1, 0)
    table["n_consistent"] = _nanmean(matrix("n_consistent"), 0)
    overall["top1"] = _nanmean(table.top1[shown].to_numpy(), 0)

    # Target predictions, scored by the shared metrics when the run was made
    metrics = run.read_metrics()
    for column in ("accuracy", "nll", "brier"):
        if column in metrics:
            table[column] = table.n_context.map(metrics.set_index("n_context")[column])
            overall[column] = table[column][shown].mean()
    return table, overall


# --- Play runs ---

def auroc(scores, labels) -> float:
    """How well scores separate yes (1) from no (0): the chance a random yes scores above a random no, ties half."""
    scores, labels = np.asarray(scores, float), np.asarray(labels) == 1
    n_yes, n_no = labels.sum(), (~labels).sum()
    if n_yes == 0 or n_no == 0:
        return np.nan
    ranks = pd.Series(scores).rank().to_numpy()
    return (ranks[labels].sum() - n_yes * (n_yes + 1) / 2) / (n_yes * n_no)


def target_scores(games: pd.DataFrame) -> pd.DataFrame:
    """Per chooser and questions asked: how often a target's answer is no (the accuracy of always answering no),
    and the AUROC of the elicitor's target predictions (none if it doesn't predict them)."""
    rows = []
    for (chooser, n_selected), group in games.groupby(["chooser", "n_selected"], sort=False):
        truth = np.concatenate(group.truth.to_list())
        row = {"chooser": chooser, "n_selected": n_selected, "always_no": 1 - truth.mean()}
        if group.p_yes.notna().all():
            row["auroc"] = auroc(np.concatenate(group.p_yes.to_list()), truth)
        rows.append(row)
    return pd.DataFrame(rows)


def play_summary(run: Run) -> pd.DataFrame:
    """Summarize a play run: one row per chooser and number of questions asked.

    n_consistent is the mean number of countries left and identified the share of games with one left, each with an
    interval; top1 (the true country ranked first) and the target-prediction metrics come from metrics.csv.
    """
    games = run.read_trials()
    metrics = run.read_metrics().set_index(["chooser", "n_selected"])
    rows = []
    for chooser, steps in games.groupby("chooser", sort=False):
        left = steps.drop_duplicates(["trial", "n_selected"]).pivot(index="trial", columns="n_selected",
                                                                     values="n_consistent")
        counts, found = left.to_numpy(float), (left.to_numpy(float) == 1).astype(float)
        found[np.isnan(counts)] = np.nan
        idx = _resample(len(counts))
        table = pd.DataFrame({"chooser": chooser, "n_selected": left.columns, "n_trials": (~np.isnan(counts)).sum(0)})
        for name, values in (("n_consistent", counts), ("identified", found)):
            table[name] = _nanmean(values, 0)
            table[f"{name}_lo"], table[f"{name}_hi"] = _interval(_nanmean(values[idx], 1))
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)

    for column in ("top1", "accuracy", "nll", "brier", "ece", "ece2"):
        if column in metrics:
            table[column] = [metrics[column].get((m, n)) for m, n in zip(table.chooser, table.n_selected)]
    return table.merge(target_scores(games), on=["chooser", "n_selected"], how="left")


def known_country(run: Run) -> dict | None:
    """How well an explicit play run's table predicts answers if the country were known: its predictions at the
    true country for every known answer of the setting's countries and questions, scored by accuracy and AUROC,
    with the accuracy of always answering no. None for other elicitors, or if the table isn't cached. Needs the
    experiment dependencies (torch)."""
    if run.model != "explicit" or run.model_run is None:
        return None
    import torch
    from experiments.bank import CountryBank
    from experiments.elicitors.explicit import table_path
    from experiments.settings import setting_parts

    bank, cfg = CountryBank.load(), run.cfg
    countries_part, questions_part = setting_parts(cfg["setting"], cfg["eval_split"])
    questions = bank.split(**cfg["split"])[questions_part]
    countries = list(bank.split_countries(**cfg["split"])[countries_part])
    path = table_path(str(run.model_run.path), run.checkpoint, questions)
    if not path.exists():
        return None
    predicted = torch.load(path).numpy()[countries]
    truth = bank.answers[countries][:, questions].numpy()
    known = ~np.isnan(truth)
    p_yes, truth = predicted[known], truth[known]
    return {"n_answers": int(known.sum()), "always_no": 1 - truth.mean(),
            "accuracy": ((p_yes > 0.5) == truth).mean(), "auroc": auroc(p_yes, truth)}


def play_costs(run: Run) -> pd.DataFrame:
    """A play run's cost per chooser: seconds per game in total, choosing questions and predicting targets, and the
    run's one-time setup (model load, plus the elicitor's table if it builds one, whose time includes the load)."""
    info = run.info
    costs, n_trials = info.get("costs") or {}, info.get("n_trials")
    setup, table = costs.get("setup") or {}, costs.get("elicitor_setup") or {}
    rows = []
    for chooser, cost in (costs.get("choosers") or {}).items():
        rows.append({"chooser": chooser, "n_trials": n_trials, "s_per_game": cost.get("s_per_trial"),
                     "select_s_per_game": cost.get("select_s", np.nan) / n_trials,
                     "target_s_per_game": cost.get("target_s", np.nan) / n_trials,
                     "passes_per_game": cost.get("passes", np.nan) / n_trials,
                     "padded_tokens_per_game": cost.get("padded_tokens", np.nan) / n_trials,
                     "setup_s": setup.get("seconds"), "table_s": table.get("seconds"),
                     "table_cached": table.get("cached")})
    return pd.DataFrame(rows)


# --- Training and baseline eval runs ---

def train_curve(run: Run) -> pd.DataFrame:
    """A training run's logged metrics by step: train/* every few steps, val/* at each evaluation."""
    path = run.path / "metrics.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows).groupby("step", as_index=False).first()


def train_summary(run: Run) -> dict:
    """A training run's best validation loss, every validation metric at that step (val_<name>; which ones depends
    on the task), and what training took."""
    curve = train_curve(run)
    best_step = run.info.get("best_step")
    at_best = curve[curve.step == best_step].iloc[0] if "step" in curve and (curve.step == best_step).any() else {}
    train_cost = (run.info.get("costs") or {}).get("train") or {}
    return {"best_val_loss": run.info.get("best_val_loss"), "best_step": best_step, "steps": run.info.get("steps"),
            **{key.replace("/", "_"): at_best[key] for key in getattr(at_best, "index", [])
               if key.startswith("val/") and key != "val/loss"},
            **{key: value for key, value in run.info.items() if key.startswith(("best_step_", "best_val_loss_"))},
            "train_s": train_cost.get("seconds", run.info.get("duration_s"))}
