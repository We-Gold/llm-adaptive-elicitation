import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from experiments import decisions, results
from experiments.paths import ROOT
from experiments.pipeline import plan, training_runs
from experiments.results import REFERENCE_CHOOSERS, Run
from experiments.status import readers

RESULTS = ROOT / "results"
SKIPPED = ("smoke", "paper/smoke")   # left out when reporting every experiment

# Every CSV column, by file: the data dictionary written to results/README.md
RUN_COLUMNS = {"run": "run folder under outputs/ (a reused training run keeps its upstream experiment's folder)",
               "kind": "train, play, context or eval",
               "approach, backbone, setting, rule, seed, ...": "the factors the experiment varies, as in its file "
               "(`approach.lr` as `lr`)"}
COLUMNS = {
    "runs.csv": {
        "status": "done, running or failed", "reused": "a training run of an upstream experiment, not run again",
        "eval_split": "the held-out part scored (val or test)", "checkpoint": "checkpoint of its model it used "
        "(best_<setting>)", "n_trials": "trials (games or histories) scored", "model_run": "training run whose "
        "model a play or context run uses", "started, finished": "start and end time", "duration_s": "wall time of "
        "the run (s)", "host": "machine", "gpu": "GPU", "git_commit": "code version, if recorded",
        "git_dirty": "uncommitted changes when it ran"},
    "training.csv": {
        "best_val_loss": "lowest validation loss (mean over the val settings)", "best_step": "its step",
        "steps": "training steps run", "val_*": "every other validation metric the task logs, per setting (loss, "
        "accuracy, brier; implicit and sequence: ig_mae, ig_spearman), at best_step", "train_s": "training time (s)"},
    "training_curves.csv": {"step": "training step", "train/*, val/*": "metrics logged at that step"},
    "context.csv": {
        "n_context": "answered questions every elicitor is given (the same histories for every run)",
        "n_trials": "trials at this length",
        "ig_ratio": "IG of the elicitor's chosen question / IG of the best question, summed over trials where some "
                    "question is informative",
        "random_ratio": "the same for a uniformly random choice", "spearman": "mean Spearman correlation of the "
        "elicitor's scores with the exact IG over the candidates", "top1": "share of trials where it chose a best "
        "question", "n_consistent": "mean countries consistent with the history",
        "accuracy, nll, brier": "the elicitor's predictions of the held-out target questions",
        "*_lo, *_hi": "95% bootstrap interval over trials"},
    "context_summary.csv": {
        "max_context": "lengths averaged over: 0..max_context",
        "ig_ratio, random_ratio, spearman, top1, accuracy, nll, brier": "context.csv's columns, averaged over the "
        "lengths", "*_lo, *_hi": "95% bootstrap interval over trials"},
    "play.csv": {
        "chooser": "who picks the questions: model (the approach under its rule), random, or exact (exact IG)",
        "n_selected": "questions asked so far", "n_trials": "games", "n_consistent": "mean countries left",
        "identified": "share of games with one country left", "top1": "share of games where the elicitor ranks the "
        "true country first", "accuracy, nll, brier, ece, ece2": "the elicitor's predictions of the target "
        "questions", "always_no": "share of target answers that are no: the accuracy of always answering no",
        "auroc": "how well the target predictions separate yes from no (0.5 is chance)",
        "*_lo, *_hi": "95% bootstrap interval over games"},
    "known_country.csv": {
        "n_answers": "every known answer of the setting's countries and questions", "accuracy, auroc":
        "explicit's table at the true country, scored on them: its predictions if the country were known",
        "always_no": "as in play.csv"},
    "costs.csv": {
        "chooser": "as in play.csv", "s_per_game": "seconds per game", "select_s_per_game": "of which choosing "
        "questions", "target_s_per_game": "of which predicting targets", "passes_per_game, padded_tokens_per_game":
        "LLM forward passes and padded tokens per game", "setup_s": "one-time setup: model load, plus the table if "
        "the elicitor builds one", "table_s": "the elicitor's one-time table (including its model load)",
        "table_cached": "the table was loaded from cache"},
    "eval.csv": {"method, n_selected, accuracy, nll, brier, ece, ece2, ...": "metrics.csv of the paper's eval",
                 "proportion": "target difficulty subset", "seed": "seed"},
}


# --- Formatting ---

def fmt(value, digits=3) -> str:
    """Format a table cell: a dash for missing, yes/no for booleans, and floats to `digits` places (scientific
    notation when they would round to zero)."""

    # Show a dash for a missing value, NaN included
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"

    # Show booleans as yes or no
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"

    # Show integers as they are
    if isinstance(value, (int, np.integer)):
        return str(value)

    # Round floats, switching to scientific notation for values that would round to zero
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}" if abs(value) >= 10 ** -digits or value == 0 else f"{value:.1e}"

    return str(value)


def with_interval(row, name, digits=3, percent=False) -> str:
    """Format a row's value of this column with its bootstrap interval, as "value [low, high]"."""

    value, low, high = row.get(name), row.get(f"{name}_lo"), row.get(f"{name}_hi")

    # Show a dash when the value is missing
    if value is None or pd.isna(value):
        return "–"

    # Show shares as percentages, with the interval in percent
    if percent:
        return f"{value:.0%} [{low * 100:.0f}, {high * 100:.0f}]"

    return f"{fmt(value, digits)} [{fmt(low, digits)}, {fmt(high, digits)}]"


def seconds(value) -> str:
    """Format a duration in seconds: whole seconds from 100 up, three significant digits below."""

    # Show a dash when the duration is missing
    if value is None or pd.isna(value):
        return "–"

    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def markdown_table(table: pd.DataFrame) -> str:
    """Render a table of strings as GitHub markdown, numbers right-aligned, and return its text."""

    # Right-align the columns whose every cell is a number
    columns = [str(column) for column in table.columns]
    numeric = r"^[-–+\d.,\[\] %e±]+$"
    align = ["---:" if table[c].astype(str).str.match(numeric).all() else "---" for c in table.columns]

    # Write the header, the alignment row and one row per table row, escaping pipes
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in table.itertuples(index=False)]

    return "\n".join(lines)


def shown_steps(steps: list, wanted: tuple) -> list:
    """Return the steps to show as columns: all of them if few, else the wanted ones present plus the last."""

    # Show every step when there are few enough
    if len(steps) <= 11:
        return steps

    return sorted({step for step in steps if step in wanted} | {steps[-1]})


# --- Collecting the experiment ---

class Experiment:
    """An experiment's file, its planned runs with their factors, and the finished ones' folders."""

    def __init__(self, name: str):
        # Plan the experiment's runs and load the ones that have started
        self.name, self.spec = name, decisions.load_experiment(name)
        self.planned = plan(name, self.spec, out_root=results.OUTPUTS)
        folders = [ROOT / run.run_dir for run in self.planned]   # reused runs' folders are relative to the repo
        self.run_names = [path.relative_to(results.OUTPUTS).as_posix() for path in folders]
        self.runs = {name: Run.load(path) for name, path in zip(self.run_names, folders)
                     if (path / "run_info.json").exists()}

        # Record each run's factors, and which runs are reused from upstream experiments
        self.factors = {name: run.factors for name, run in zip(self.run_names, self.planned)}
        self.reused = {name for name, run in zip(self.run_names, self.planned) if run.reused}

        # Find the factors that vary, as columns named by their last part (approach.lr -> lr)
        keys = list(dict.fromkeys(key for factors in self.factors.values() for key in factors))
        values = {key: {repr(f[key]): f[key] for f in self.factors.values() if key in f} for key in keys}
        self.varied = [key for key in keys if len(values[key]) > 1]
        self.fixed = {key: next(iter(values[key].values())) for key in keys if len(values[key]) == 1}

        # Find the varied factors that tell trained models apart
        train_keys = set(self.spec.get("train") or {}) | {"approach"}
        self.model_columns = [decisions.short_name(key) for key in self.varied if key in train_keys]

    @property
    def missing(self) -> list[str]:
        """Return the planned runs that haven't finished."""
        return [name for name in self.run_names if name not in self.runs or not self.runs[name].done]

    def done(self, kind: str) -> list[tuple[str, Run]]:
        """Return the finished runs of this kind, with their names."""
        return [(name, run) for name, run in self.runs.items() if run.kind == kind and run.done]

    def ids(self, name: str) -> dict:
        """Return a run's identifying columns: its folder, kind and varied factors."""

        factors = self.factors[name]

        return {"run": name, "kind": self.runs[name].kind,
                **{decisions.short_name(key): factors.get(key) for key in self.varied}}

    def order(self, column: pd.Series) -> pd.Series:
        """Map run names to a sort key that puts runs in the order the experiment file plans them."""

        position = {name: i for i, name in enumerate(self.run_names)}

        return column.map(lambda name: position.get(name, len(position)))


def collect(experiment: Experiment) -> dict[str, pd.DataFrame]:
    """Build every CSV table of the experiment from its run folders, and return them by file name."""

    run_rows = []

    # Add one row per started run, from its run info
    for name, run in experiment.runs.items():
        info = run.info
        run_rows.append({**experiment.ids(name), "status": info.get("status"), "reused": name in experiment.reused,
                         "eval_split": run.eval_split, "checkpoint": run.checkpoint, "n_trials": info.get("n_trials"),
                         "model_run": run.model_run and run.model_run.path.relative_to(ROOT).as_posix(),
                         "started": info.get("started"), "finished": info.get("finished"),
                         "duration_s": info.get("duration_s"), "host": info.get("host"), "gpu": info.get("gpu"),
                         "git_commit": (info.get("git_commit") or "")[:7] or None, "git_dirty": info.get("git_dirty")})

    tables = {"runs.csv": pd.DataFrame(run_rows)}

    def gather(kind, summarize):
        """Stack the summaries of the finished runs of this kind, each row prefixed with its run's ids."""

        parts = [pd.concat([pd.DataFrame(experiment.ids(name), index=table.index), table], axis=1)
                 for name, run in experiment.done(kind) for table in [summarize(run)]]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # Summarize the training runs
    tables["training.csv"] = gather("train", lambda run: pd.DataFrame([results.train_summary(run)]))
    tables["training_curves.csv"] = gather("train", results.train_curve)

    # Summarize the context runs per length and over all lengths
    context = {run.path: results.context_summary(run) for _, run in experiment.done("context")}
    tables["context.csv"] = gather("context", lambda run: context[run.path][0])
    tables["context_summary.csv"] = gather("context", lambda run: pd.DataFrame([context[run.path][1]]))

    # Summarize the play runs: their games, their costs, and explicit's predictions if the country were known
    tables["play.csv"] = gather("play", results.play_summary)
    tables["costs.csv"] = gather("play", results.play_costs)
    tables["known_country.csv"] = gather("play", lambda run: pd.DataFrame(
        [known] if (known := results.known_country(run)) else []))

    # Summarize the paper's eval runs
    tables["eval.csv"] = gather("eval", lambda run: results.eval_summary(run).assign(
        proportion=run.info.get("proportion"), seed=run.info.get("seed")))

    return tables


# --- The report's sections ---

def factor_cells(experiment: Experiment, row, columns: list[str] | None = None) -> dict:
    """Return a row's varied factors (or just these columns of them), formatted, under their short names."""

    columns = [decisions.short_name(key) for key in experiment.varied] if columns is None else columns

    return {column: fmt(row.get(column)) for column in columns}


def collapse_references(experiment: Experiment, table: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Show a reference chooser's rows once when they're the same for every model (random and exact choices don't
    depend on the model), else once per model, and return the table."""

    # Group the reference rows by everything but the model's factors and the values
    model_columns = [column for column in experiment.model_columns if column in table]
    by = ["Chooser"] + [column for column in table if column not in model_columns + value_columns + ["Chooser"]]
    keep = [table[~table.Chooser.isin(REFERENCE_CHOOSERS)]]

    # Keep one row, marked (any), for each group whose values match across models
    for _, rows in table[table.Chooser.isin(REFERENCE_CHOOSERS)].groupby(by, sort=False):
        same = len(rows[value_columns].astype(str).drop_duplicates()) == 1
        keep.append(rows.iloc[:1].assign(**{column: "(any)" for column in model_columns}) if same else rows)

    return pd.concat(keep)


def section_training(experiment: Experiment, tables) -> list[str]:
    """Return the lines of the report's training section, one row per trained model, or nothing without training
    runs."""

    training = tables["training.csv"]

    # Leave the section out without training runs
    if training.empty:
        return []

    val_columns = [column for column in training.columns if column.startswith("val_")]
    rows = []

    # Add one row per trained model, in planned order
    for _, row in training.sort_values("run", key=experiment.order).iterrows():
        rows.append({**factor_cells(experiment, row, experiment.model_columns),
                     "Best val loss": fmt(row.best_val_loss, 4),
                     **{f"Val {column[4:].replace('_', ' ')}": fmt(row[column]) for column in val_columns},
                     "Best step": fmt(row.best_step), "Train time (s)": seconds(row.train_s),
                     **({"Reused from": row.run.split("/")[0] if row.run in experiment.reused else ""}
                        if experiment.reused else {})})

    return ["## Training", "",
            "Best val loss is the mean over the val settings; each setting's metrics are at its own best step, "
            "whose checkpoint the evaluations in that setting use.", "", markdown_table(pd.DataFrame(rows)), ""]


def section_context(experiment: Experiment, tables) -> list[str]:
    """Return the lines of the report's context section: each elicitor's choices averaged over the context lengths, then
    by length; or nothing without context runs."""

    per_length, summary = tables["context.csv"], tables["context_summary.csv"]

    # Leave the section out without context runs
    if summary.empty:
        return []

    # Average over the context lengths
    summary = summary.sort_values("run", key=experiment.order)
    max_context = int(summary.max_context.iloc[0])
    rows = [{**factor_cells(experiment, row), "IG ratio": with_interval(row, "ig_ratio"),
             "Random choice": fmt(row.random_ratio), "Spearman": with_interval(row, "spearman"),
             "Top-1": fmt(row.top1), "Accuracy": fmt(row.get("accuracy")), "NLL": fmt(row.get("nll"))}
            for _, row in summary.iterrows()]
    lines = ["## Context: choosing a question given the same answered questions", "",
             "Every elicitor gets the same histories of answered questions and is scored against the exact IG. "
             "**IG ratio** is the IG of its chosen question over the IG of the best one, pooled over trials; "
             "**Spearman** compares its ranking of all candidates with the exact IG.", "",
             f"### Mean over 0–{max_context} answered questions", "", markdown_table(pd.DataFrame(rows)), ""]

    # Show the IG ratio and Spearman at each context length
    lengths = shown_steps(sorted(per_length.n_context.unique()), (0, 1, 2, 4, 6, 8, 10, 15))

    # Add a table per metric, with a column per shown context length
    for title, column in (("IG ratio", "ig_ratio"), ("Spearman", "spearman")):
        wide = per_length.pivot(index="run", columns="n_context", values=column)[lengths]
        rows = [{**factor_cells(experiment, row), **{str(n): fmt(wide.loc[row.run, n]) for n in lengths}}
                for _, row in summary.iterrows()]
        lines += [f"### {title} by answered questions", "", markdown_table(pd.DataFrame(rows)), ""]

    return lines


def section_play(experiment: Experiment, tables) -> list[str]:
    """Return the lines of the report's play section: countries left by questions asked, the scores after the last
    question, and explicit's scores if the country were known; or nothing without play runs."""

    play = tables["play.csv"]

    # Leave the section out without play runs
    if play.empty:
        return []

    play = play.sort_values("run", key=experiment.order, kind="stable")
    steps = shown_steps(sorted(play.n_selected.unique()), (0, 1, 2, 3, 4, 6, 8, 10))
    last = play.n_selected.max()
    lines = ["## Play: games where each chooser picks its own questions", "",
             "**Chooser** says who picks the questions: `model` the approach under its rule, `random` uniformly at "
             "random, `exact` the exact information gain. Random and exact choices don't depend on the model, so "
             "their rows are shown once, as `(any)`, when every model's games give the same.", "",
             "### Countries left by questions asked", ""]

    # Show the countries left after each number of questions
    wide = play.pivot_table(index=["run", "chooser"], columns="n_selected", values="n_consistent", sort=False)[steps]
    rows = [{**factor_cells(experiment, experiment.ids(run)), "Chooser": chooser,
             **{str(n): fmt(wide.loc[(run, chooser), n], 1) for n in steps}} for run, chooser in wide.index]
    lines += [markdown_table(collapse_references(experiment, pd.DataFrame(rows), [str(n) for n in steps])), ""]

    # Score the games after the last question
    final = play[play.n_selected == last]
    values = ["Countries left", "Identified", "Top-1", "Accuracy", "Always no", "AUROC", "NLL", "ECE²"]
    rows = [{**factor_cells(experiment, row), "Chooser": row.chooser,
             "Countries left": with_interval(row, "n_consistent", digits=1),
             "Identified": with_interval(row, "identified", percent=True), "Top-1": fmt(row.get("top1")),
             "Accuracy": fmt(row.get("accuracy")), "Always no": fmt(row.get("always_no")),
             "AUROC": fmt(row.get("auroc")), "NLL": fmt(row.get("nll")), "ECE²": fmt(row.get("ece2"))}
            for _, row in final.iterrows()]
    lines += [f"### After {last} questions", "",
              "Top-1 is the share of games where the elicitor ranks the true country first. Accuracy, AUROC, NLL "
              "and ECE² score its predictions of the held-out target questions (5 per game, so accuracy is good "
              "to about ±0.03). Most answers are no, so compare accuracy with **Always no**, the accuracy of "
              "always answering no; **AUROC** says how well the predictions separate yes from no (0.5 is chance).",
              "", markdown_table(collapse_references(experiment, pd.DataFrame(rows), values)), ""]

    # Show the most explicit's target predictions could reach: its table's answers for the true country
    known = tables["known_country.csv"]

    # Add the known-country table when explicit recorded one
    if not known.empty:
        known = known.sort_values("run", key=experiment.order)
        rows = [{**factor_cells(experiment, row), "Answers": f"{int(row.n_answers):,}", "Accuracy": fmt(row.accuracy),
                 "Always no": fmt(row.always_no), "AUROC": fmt(row.auroc)} for _, row in known.iterrows()]
        lines += ["### Explicit if the country were known", "",
                  "Explicit's table at the true country, scored on every known answer of the setting's countries "
                  "and questions: the best its target predictions could do if the questions identified the "
                  "country for sure. Compare with its row above under the `exact` chooser, which identifies it.",
                  "", markdown_table(pd.DataFrame(rows)), ""]

    return lines


def section_costs(experiment: Experiment, tables) -> list[str]:
    """Return the lines of the report's costs section, the time and LLM passes of each model's games and setup, or
    nothing without play runs."""

    costs = tables["costs.csv"]
    costs = costs[costs.chooser == "model"] if not costs.empty else costs

    # Leave the section out without the model's play costs
    if costs.empty:
        return []

    # Cost every run as if from scratch, counting a cached table's build time
    setup = costs[["setup_s", "table_s"]].max(axis=1)
    costs = costs.assign(from_scratch_s=setup + costs.n_trials * costs.s_per_game)

    rows = [{**factor_cells(experiment, row), "s / game": seconds(row.s_per_game),
             "choosing (s / game)": seconds(row.select_s_per_game), "predicting (s / game)":
             seconds(row.target_s_per_game), "Passes / game": "–" if pd.isna(row.passes_per_game) else f"{row.passes_per_game:,.0f}",
             "Setup (s)": seconds(row.setup_s), "Table (s)": seconds(row.table_s),
             "Whole run (s)": seconds(row.from_scratch_s)}
            for _, row in costs.sort_values("run", key=experiment.order).iterrows()]

    return ["## Costs", "",
            "Time per game with the model choosing, and the one-time setup: the model load, plus the table for an "
            "elicitor that builds one (its time includes the load). **Passes / game** counts the LLM forward passes "
            "during games; an elicitor with a table makes its passes in the setup instead. **Whole run** is the "
            "setup (building the table even when it was cached) plus every game of the run: the fair comparison of a whole "
            "run. GPUs differ between runs.", "",
            markdown_table(pd.DataFrame(rows)), ""]


def section_eval(experiment: Experiment, tables) -> list[str]:
    """Return the lines of the report's section on the paper's eval, the target accuracy after the last question
    averaged over seeds, or nothing without eval runs."""

    evals = tables["eval.csv"]

    # Leave the section out without eval runs
    if evals.empty:
        return []

    # Keep each run's last question, and group the seeds of each model, target subset and method
    last = evals[evals.n_selected == evals.groupby("run").n_selected.transform("max")]
    last = last.assign(model=[experiment.runs[run].model for run in last.run])
    grouped = last.groupby(["model", "proportion", "method"], dropna=False, sort=False).accuracy

    rows = [{"Model": model, "Targets": fmt(proportion) if not pd.isna(proportion) else "all", "Method": method,
             "Accuracy": f"{group.mean():.3f} ± {group.std():.3f}" if len(group) > 1 else fmt(group.mean()),
             "Seeds": len(group)} for (model, proportion, method), group in grouped]

    return ["## The paper's eval", "", "Target accuracy after the last question; mean ± sd over seeds.", "",
            markdown_table(pd.DataFrame(rows)), ""]


def section_decided(experiment: Experiment) -> list[str]:
    """Return the lines of the report's section on what the experiment decided for the experiments that depend on it:
    its rules' results and its conclusion, or that a decision other configs read is still to be written."""

    lines = []

    # Read the decision rules and where their decisions are written
    rules = experiment.spec.get("decide")
    path = decisions.decisions_path(experiment.name)

    # Show the rules and the decisions they wrote, once written
    if rules:
        rule_text = ", ".join(f"`{key}` by {rule}" for key, rule in rules.items())
        written = f"\n```yaml\n{path.read_text().rstrip()}\n```" if path.exists() else "not yet (no finished runs)"
        lines += [f"Decided {rule_text}, in `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}`: "
                  f"{written}", ""]

    # Read the conclusion written by hand
    conclusion = experiment.spec.get("conclusion")

    # Show the conclusion's values and its reason
    if conclusion:
        values = {key: value for key, value in OmegaConf.to_container(conclusion).items() if key != "reason"}
        lines += [f"Concluded, in `conf/experiment/{experiment.name}.yaml`:", "", "```yaml",
                  yaml.safe_dump(values, sort_keys=False).rstrip(), "```", "", f"Reason: {conclusion.get('reason')}",
                  ""]

    # Find the experiments that read this one's decisions
    read_by = readers().get(experiment.name)

    # Ask for a conclusion when other experiments read one that isn't written
    if read_by and not rules and not conclusion:
        lines += [f"Read by {', '.join(read_by)}, but not concluded yet: write `conclusion:` (with its `reason`) in "
                  f"`conf/experiment/{experiment.name}.yaml` once these results answer the question.", ""]

    return ["## Decided", "", *lines] if lines else []


def report(experiment: Experiment, tables: dict[str, pd.DataFrame]) -> str:
    """Return the markdown report of an experiment's tables."""

    # State the experiment's question and what it depends on
    runs = tables["runs.csv"]
    commits = sorted(set(runs.git_commit.dropna())) if "git_commit" in runs else []
    lines = [f"# {experiment.name}", ""]

    # Quote the experiment's question
    if experiment.spec.get("question"):
        lines += [f"> {experiment.spec.question}", ""]

    # Link the reports of the experiments it depends on
    if experiment.spec.get("depends_on"):
        lines += ["Depends on " + ", ".join(f"[{name}](../{name}/REPORT.md)" for name in experiment.spec.depends_on)
                  + ".", ""]

    # Date the report by its newest run, not by when it was written, so rewriting unchanged results changes nothing
    finished = len(experiment.run_names) - len(experiment.missing)
    latest = max((t for t in runs.get("finished", pd.Series(dtype=str)).dropna()), default="?")
    reused = f", {len(experiment.reused)} of them reused trainings of upstream experiments" if experiment.reused else ""
    lines += [f"{finished} of {len(experiment.run_names)} planned runs finished{reused}, the last on "
              f"{str(latest)[:10]}. Code version: " + (", ".join(f"`{c}`" for c in commits) or "not recorded") + ".",
              ""]

    # List the unfinished runs and the factors every run shares
    if experiment.missing:
        shown = experiment.missing[:10]
        more = f" and {len(experiment.missing) - 10} more" if len(experiment.missing) > 10 else ""
        lines += ["**Not finished, so left out:** " + ", ".join(f"`{name}`" for name in shown) + more, ""]

    # List the factors every run shares
    if experiment.fixed:
        lines += ["Fixed across runs: " + ", ".join(f"{decisions.short_name(key)} `{value}`"
                                                    for key, value in experiment.fixed.items()) + ".", ""]

    # Explain the intervals, then add every section
    lines += [f"Brackets are 95% bootstrap intervals over trials ({results.N_BOOT} resamples). These tables are "
              "rounded views of the CSVs in this folder; [the README](../README.md) describes their columns.", ""]

    # Add each section, which is empty for kinds the experiment didn't run
    for section in (section_training, section_context, section_play, section_costs, section_eval):
        lines += section(experiment, tables)

    lines += section_decided(experiment)

    return "\n".join(lines)


# --- Writing ---

def build(name: str) -> Path:
    """Write results/<experiment>/: every non-empty CSV table, its decisions (if it decides by rule) and REPORT.md.
    Return the folder."""

    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(name)
    tables = collect(experiment)

    # Write each table, and delete a stale one whose runs are gone
    for table_name in COLUMNS:
        path = out / table_name

        # Keep the file only when its table has rows
        if tables.get(table_name) is not None and not tables[table_name].empty:
            tables[table_name].convert_dtypes().to_csv(path, index=False, float_format="%.6g")   # 3, not 3.0
        elif path.exists():
            path.unlink()   # remove a table whose runs are gone

    # Write the decisions when the experiment decides by rule
    if experiment.spec.get("decide"):
        decisions.write_decisions(name, *training_runs(name))

    (out / "REPORT.md").write_text(report(experiment, tables))

    return out


def experiment_names() -> list[str]:
    """Return the name of every experiment file, the paper's included (paper/fig4)."""

    folder = decisions.EXPERIMENTS

    return sorted(path.relative_to(folder).with_suffix("").as_posix() for path in folder.rglob("*.yaml"))


def write_index() -> None:
    """Write results/README.md: the reports present and what every CSV column means."""

    # List the experiments that have a report, with their questions
    reports = [name for name in experiment_names() if (RESULTS / name / "REPORT.md").exists()]
    lines = ["# Results", "", "Each experiment's numbers, rebuilt from its run folders by `make report EXP=<name>` "
             "(`make report` for all). `REPORT.md` holds readable tables; the CSVs hold every value, one row per "
             "run and step, and join on `run` to `runs.csv`. Do not edit them by hand.", "",
             "| Experiment | Question |", "| --- | --- |"]

    # Add one row per report, linking it
    for name in reports:
        lines.append(f"| [{name}]({name}/REPORT.md) | {decisions.load_experiment(name).get('question') or '–'} |")

    # Describe the columns every CSV shares, then each file's own
    lines += ["", "## Columns", "", "Every CSV starts with " + ", ".join(f"`{k}` ({v})" for k, v in RUN_COLUMNS.items())
              + ".", ""]

    # Add a column table per CSV file
    for name, columns in COLUMNS.items():
        lines += [f"### {name}", "", "| Column | Meaning |", "| --- | --- |"]
        lines += [f"| `{column}` | {meaning} |" for column, meaning in columns.items()] + [""]

    (RESULTS / "README.md").write_text("\n".join(lines))


def main():
    """Build the reports of the named experiments (default: every one with runs), then the results index."""

    # Read which experiments to report
    parser = argparse.ArgumentParser(description="Write each experiment's CSVs and REPORT.md to results/.")
    parser.add_argument("experiments", nargs="*", help="experiment files (default: every one with runs, but smoke)")
    args = parser.parse_args()
    names = args.experiments or [name for name in experiment_names()
                                 if name not in SKIPPED and (results.OUTPUTS / name).is_dir()]

    # Build each report, skipping an experiment whose upstream decisions aren't written yet
    for name in names:
        try:
            out = build(name)
        except (ValueError, InterpolationResolutionError) as error:   # e.g. its upstream decisions don't exist yet
            print(f"skipped {name}: {decisions.explain(error)}")
            continue
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/REPORT.md")

    write_index()


if __name__ == "__main__":
    main()
