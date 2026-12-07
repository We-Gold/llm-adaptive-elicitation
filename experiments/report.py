"""Write an experiment's results for sharing: tidy CSVs and a markdown report of tables, in results/<experiment>/.

    uv run --group experiments python -m experiments.report compare [tune ...]   # no names: every experiment

Everything is rebuilt from the run folders under outputs/<experiment>/ through experiments/results.py, so the
CSVs, the report and the notebooks agree. The report has a section per kind of run the experiment has (training,
context, sweeps, play, costs, baseline eval) and lists the planned runs that haven't finished. results/README.md
indexes the reports and describes every CSV column.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from experiments import results
from experiments.paths import ROOT
from experiments.pipeline import EXPERIMENTS, plan
from experiments.results import REFERENCE_METHODS, Run

RESULTS = ROOT / "results"
SKIPPED = ("smoke",)   # left out when reporting every experiment

# Every CSV column, by file: the data dictionary written to results/README.md
RUN_COLUMNS = {"experiment": "experiment file in conf/experiment/", "run": "run folder under outputs/<experiment>/",
               "kind": "train, play, context or eval", "model": "elicitor (play, context), task (train) or baseline "
               "model (eval)"}
COLUMNS = {
    "runs.csv": {
        "step": "the experiment file's step that made the run", "status": "done, running or failed",
        "backbone": "LLM the model was trained on", "eval_split": "question split scored (val or test)",
        "eval_countries, eval_questions": "countries hidden and questions asked (split parts; differ for split "
        "unit both)", "setting": "split unit both: A (known countries, new questions), B (new countries, known "
        "questions) or C (both new)", "checkpoint": "checkpoint of its model it used (best, best_A, ...)",
        "n_trials": "trials (games or histories) scored", "seed": "seed of the trials",
        "model_run": "training run whose model a play or context run uses",
        "settings": "the run's Hydra overrides after its model's training overrides, minus folder paths; the "
                    "settings that differ between runs also get a column each",
        "started, finished": "start and end time", "duration_s": "wall time of the run (s)", "host": "machine", "gpu": "GPU",
        "git_commit": "code version, if recorded", "git_dirty": "uncommitted changes when it ran"},
    "training.csv": {
        "best_val_loss": "lowest validation loss", "best_step": "step of the lowest validation loss (the model used)",
        "steps": "training steps run", "val_*": "every other validation metric the task logs (accuracy, brier; "
        "implicit: ig_mae, ig_spearman), at best_step", "train_s": "training time (s)"},
    "training_curves.csv": {"step": "training step", "train/*, val/*": "metrics logged at that step"},
    "selection.csv": {
        "step": "training step whose runs (configs) are compared", "label_smoothing": "the variant: runs are "
        "compared only at the same task.label_smoothing, since smoothing raises val loss by construction",
        "setting": "A, B or C",
        "shared_run": "the config with the lowest mean over settings of its best val loss in each",
        "best_run": "the config with the lowest val loss in this setting", "chosen_run": "the config used for this "
        "setting: best_run if it beats shared_run by more than noise, else shared_run",
        "difference, difference_lo, difference_hi": "shared_run's minus best_run's val loss over the setting's val "
        "examples, with a 95% paired bootstrap interval", "checkpoint": "the chosen run's checkpoint for the "
        "setting", "best_step": "its step", "val_loss, shared_val_loss": "the chosen and the shared config's val "
        "loss in the setting"},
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
        "method": "who chooses the questions: model_ig (the elicitor), random, or oracle_ig (exact IG)",
        "n_selected": "questions asked so far", "n_trials": "games", "n_consistent": "mean countries left",
        "identified": "share of games with one country left", "top1": "share of games where the elicitor ranks the "
        "true country first", "accuracy, nll, brier, ece, ece2": "the elicitor's predictions of the target "
        "questions", "*_lo, *_hi": "95% bootstrap interval over games"},
    "costs.csv": {
        "method": "as in play.csv", "s_per_game": "seconds per game", "select_s_per_game": "of which choosing "
        "questions", "target_s_per_game": "of which predicting targets", "passes_per_game, padded_tokens_per_game":
        "LLM forward passes and padded tokens per game", "setup_s": "one-time setup: model load, plus the table if "
        "the elicitor builds one", "table_s": "the elicitor's one-time table (including its model load)",
        "table_cached": "the table was loaded from cache"},
    "eval.csv": {"method, n_selected, accuracy, nll, brier, ece, ece2, ...": "metrics.csv of the baseline eval",
                 "proportion": "target difficulty subset", "seed": "seed"},
}


# --- Formatting ---

def fmt(value, digits=3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}" if abs(value) >= 10 ** -digits or value == 0 else f"{value:.1e}"
    return str(value)


def with_interval(row, name, digits=3, percent=False) -> str:
    value, low, high = row.get(name), row.get(f"{name}_lo"), row.get(f"{name}_hi")
    if value is None or pd.isna(value):
        return "–"
    if percent:
        return f"{value:.0%} [{low * 100:.0f}, {high * 100:.0f}]"
    return f"{fmt(value, digits)} [{fmt(low, digits)}, {fmt(high, digits)}]"


def seconds(value) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def markdown_table(table: pd.DataFrame) -> str:
    """Render a table of strings as GitHub markdown, numbers right-aligned."""
    columns = [str(column) for column in table.columns]
    numeric = r"^[-–+\d.,\[\] %e±]+$"
    align = ["---:" if table[c].astype(str).str.match(numeric).all() and c != "Run" else "---" for c in table.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def shown_steps(steps: list, wanted: tuple) -> list:
    """The steps to show as columns: all of them if few, else the wanted ones present plus the last."""
    if len(steps) <= 11:
        return steps
    return sorted({step for step in steps if step in wanted} | {steps[-1]})


# --- Collecting the experiment ---

def planned(experiment: str) -> tuple[str, list[str], list[str]]:
    """The experiment file's description, its runs in step order, and those not finished; empty without a file."""
    path = EXPERIMENTS / f"{experiment}.yaml"
    if not path.exists():
        return "", [], []
    lines = path.read_text().splitlines()
    description = " ".join(line.lstrip("# ").strip() for line in lines[:next(
        (i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))])
    runs = plan(experiment, OmegaConf.load(path))
    names = [run.run_dir.relative_to(Path("outputs") / experiment).as_posix() for run in runs]
    return description, names, [name for run, name in zip(runs, names) if not run.is_done()]


def with_run(table: pd.DataFrame, run: Run) -> pd.DataFrame:
    """Prefix a run's table with the columns that identify the run."""
    ids = pd.DataFrame({"experiment": run.experiment, "run": run.name, "kind": run.kind, "model": run.model},
                       index=table.index)
    return pd.concat([ids, table], axis=1)


def collect(experiment: str) -> dict[str, pd.DataFrame]:
    """Every CSV table of the experiment, from its run folders."""
    runs = results.find_runs(experiment, finished_only=False)
    finished = [run for run in runs if run.done]
    by_kind = {kind: [run for run in finished if run.kind == kind] for kind in ("train", "context", "play", "eval")}
    varying = results.varying_settings(finished)

    run_rows = []
    for run in runs:
        info, settings = run.info, run.settings
        run_rows.append({"experiment": run.experiment, "run": run.name, "kind": run.kind, "model": run.model,
                         "step": run.step, "status": info.get("status"), "backbone": run.backbone,
                         "eval_split": run.eval_split, "eval_countries": run.eval_countries,
                         "eval_questions": run.eval_questions, "setting": run.setting,
                         "checkpoint": run.checkpoint, "n_trials": info.get("n_trials"),
                         "seed": info.get("seed"), "model_run": run.model_run and run.model_run.path.relative_to(
                             ROOT).as_posix(),
                         "settings": "; ".join(f"{k}={v}" for k, v in settings.items()),
                         "started": info.get("started"), "finished": info.get("finished"),
                         "duration_s": info.get("duration_s"),
                         "host": info.get("host"), "gpu": info.get("gpu"),
                         "git_commit": (info.get("git_commit") or "")[:7] or None, "git_dirty": info.get("git_dirty")})
        # A column per setting that differs between runs, unless a column above already says it
        run_rows[-1] |= {key: settings.get(key) for key in varying if key not in run_rows[-1]}
    tables = {"runs.csv": pd.DataFrame(run_rows)}

    def gather(kind, summarize):
        parts = [with_run(summarize(run), run) for run in by_kind[kind]]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    tables["training.csv"] = gather("train", lambda run: pd.DataFrame([results.train_summary(run)]))
    tables["training_curves.csv"] = gather("train", results.train_curve)
    selections = [results.select_per_setting(group_runs).assign(experiment=experiment, step=step,
                                                                 label_smoothing=smoothing)
                  for (step, smoothing), group_runs in group_by_variant(by_kind["train"]).items()]
    selections = [table for table in selections if not table.empty]
    tables["selection.csv"] = pd.concat(selections, ignore_index=True) if selections else pd.DataFrame()
    context = {run.name: results.context_summary(run) for run in by_kind["context"]}
    tables["context.csv"] = gather("context", lambda run: context[run.name][0])
    tables["context_summary.csv"] = gather("context", lambda run: pd.DataFrame([context[run.name][1]]))
    tables["play.csv"] = gather("play", results.play_summary)
    tables["costs.csv"] = gather("play", results.play_costs)
    tables["eval.csv"] = gather("eval", lambda run: results.eval_summary(run).assign(
        proportion=run.info.get("proportion"), seed=run.info.get("seed")))
    return tables


def group_by_variant(runs: list[Run]) -> dict[tuple[str, float], list[Run]]:
    """Training runs by the step that made them and their label smoothing: the runs selection compares. Label
    smoothing is a variant reported on its own, not a setting to select, since it raises val loss by construction."""
    groups = {}
    for run in runs:
        smoothing = run.settings.get("task.label_smoothing", run.cfg.get("task", {}).get("label_smoothing"))
        groups.setdefault((run.step, smoothing), []).append(run)
    return groups


# --- The report's sections ---

def run_order(names: list[str]):
    """Sort key putting runs in the experiment file's order, then any others by name."""
    position = {name: i for i, name in enumerate(names)}
    return lambda name: (position.get(name, len(position)), name)


def swept_steps(runs: pd.DataFrame, kind: str) -> set[str]:
    """Steps of a kind that ran more than once (a sweep)."""
    counts = runs[(runs.kind == kind) & (runs.status == "done")].groupby("step").size()
    return set(counts[counts > 1].index)


def reference_rows(table: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Keep one row of each reference method when every run gives it the same values, else one per run."""
    keep = []
    for _, rows in table.groupby("label", sort=False):
        same = rows[value_columns].astype(str).drop_duplicates()
        keep.append(rows.iloc[:1].assign(Run="(every run)") if len(same) == 1 else rows)
    return pd.concat(keep) if keep else table


def setting_columns(runs: pd.DataFrame, run: str) -> dict:
    """The Setting and Checkpoint cells of a play / context run, for experiments on split unit both only."""
    if "setting" not in runs or runs.setting.isna().all():
        return {}
    return {"Setting": fmt(runs.loc[run, "setting"]), "Checkpoint": fmt(runs.loc[run, "checkpoint"])}


def section_selection(tables, order) -> list[str]:
    selection = tables.get("selection.csv")
    if selection is None or selection.empty:
        return []
    lines = ["## Model selection per setting", "",
             "Each label smoothing value is its own variant, compared in the game rather than by val loss (smoothing "
             "raises val loss by construction). Within a variant, each setting picks its own config and checkpoint "
             "on its own val data. The **shared** config has the "
             "lowest val loss averaged over the settings; a setting uses another config only if that one's val loss "
             "there is lower by more than noise (the 95% paired bootstrap interval of the difference, over the "
             "setting's val examples, excludes 0).", ""]
    for (step, smoothing), rows in selection.groupby(["step", "label_smoothing"], sort=False, dropna=False):
        step_runs = [run for run in results.find_runs(rows.experiment.iloc[0]) if run.step == step]
        varying = results.varying_settings(step_runs)   # the swept settings
        settings = {run.name: run.settings for run in step_runs}
        table = [{"Setting": row.setting, "Chosen run": row.chosen_run,
                  **{key: fmt(settings[row.chosen_run].get(key)) for key in varying},
                  "Checkpoint": row.checkpoint, "Best step": fmt(row.best_step), "Val loss": fmt(row.val_loss, 4),
                  "Best other run": "–" if row.best_run == row.shared_run else row.best_run,
                  "Shared − best [95%]": "–" if np.isnan(row.difference) else
                  f"{row.difference:+.4f} [{row.difference_lo:+.4f}, {row.difference_hi:+.4f}]"}
                 for _, row in rows.iterrows()]
        lines += [f"### {step}, label smoothing {fmt(smoothing)} (shared: {rows.shared_run.iloc[0]})", "",
                  markdown_table(pd.DataFrame(table)), ""]
    return lines


def section_training(tables, order) -> list[str]:
    training = tables["training.csv"]
    if training.empty:
        return []
    runs = tables["runs.csv"].set_index("run")
    varying = results.varying_settings([Run.load(results.OUTPUTS / e / r) for e, r in zip(training.experiment,
                                                                                            training.run)])
    val_columns = [column for column in training.columns if column.startswith("val_")]
    rows = []
    for _, row in training.sort_values("run", key=lambda s: s.map(order)).iterrows():
        settings = Run.load(results.OUTPUTS / row.experiment / row.run).settings
        rows.append({"Run": row.run, "Task": row.model, "Backbone": fmt(runs.loc[row.run, "backbone"]),
                     **{key: fmt(settings.get(key)) for key in varying if key != "task"},
                     "Best val loss": fmt(row.best_val_loss, 4), "Best step": fmt(row.best_step),
                     **{f"Val {column[4:].replace('_', ' ')}": fmt(row[column]) for column in val_columns},
                     "Train time (s)": seconds(row.train_s)})
    return ["## Training", "",
            "Validation metrics are at the best step, whose model the other runs use.", "",
            markdown_table(pd.DataFrame(rows)), ""]


def section_context(tables, order) -> list[str]:
    per_length, summary = tables["context.csv"], tables["context_summary.csv"]
    if summary.empty:
        return []
    runs = tables["runs.csv"].set_index("run")
    swept = swept_steps(tables["runs.csv"], "context")
    single = summary[~summary.run.str.split("/").str[0].isin(swept)].sort_values("run", key=lambda s: s.map(order))
    if single.empty:
        return []
    max_context = int(single.max_context.iloc[0])
    lines = ["## Context: choosing a question given the same answered questions", "",
             "Every elicitor gets the same histories of answered questions and is scored against the exact IG. "
             "**IG ratio** is the IG of its chosen question over the IG of the best one, pooled over trials; "
             "**Spearman** compares its ranking of all candidates with the exact IG.", "",
             f"### Mean over 0–{max_context} answered questions", ""]
    rows = [{"Run": row.run, "Model": row.model, "Backbone": fmt(runs.loc[row.run, "backbone"]),
             "Split": fmt(runs.loc[row.run, "eval_split"]),
             **setting_columns(runs, row.run), "IG ratio": with_interval(row, "ig_ratio"),
             "Random choice": fmt(row.random_ratio), "Spearman": with_interval(row, "spearman"),
             "Top-1": fmt(row.top1), "Accuracy": fmt(row.get("accuracy")), "NLL": fmt(row.get("nll"))}
            for _, row in single.iterrows()]
    lines += [markdown_table(pd.DataFrame(rows)), ""]

    # Per context length, for ig_ratio (with the random choice) and Spearman
    shown = per_length[per_length.run.isin(single.run)]
    lengths = shown_steps(sorted(shown.n_context.unique()), (0, 1, 2, 4, 6, 8, 10, 15))
    for title, column, reference in (("IG ratio", "ig_ratio", "random_ratio"), ("Spearman", "spearman", None)):
        wide = shown.pivot(index="run", columns="n_context", values=column)[lengths]
        wide = wide.loc[sorted(wide.index, key=order)]
        models = single.set_index("run").model
        table = pd.DataFrame({"Run": wide.index, "Model": models[wide.index].to_numpy(),
                              **{str(n): wide[n].map(fmt).to_numpy() for n in lengths}})
        if reference:
            random = shown.pivot(index="run", columns="n_context", values=reference)[lengths]
            random = random.loc[wide.index]
            extra = pd.DataFrame({"Run": random.index, "Model": "random choice", "label": "random",
                                  **{str(n): random[n].map(fmt).to_numpy() for n in lengths}})
            table = pd.concat([table, reference_rows(extra, [str(n) for n in lengths]).drop(columns="label")])
        lines += [f"### {title} by answered questions", "", markdown_table(table), ""]
    return lines


def section_sweeps(tables, order) -> list[str]:
    runs, summary = tables["runs.csv"], tables["context_summary.csv"]
    swept = sorted(swept_steps(runs, "context"), key=order)
    if not swept:
        return []
    training = tables["training.csv"]
    best_loss = {f"outputs/{e}/{r}": loss for e, r, loss in zip(training.experiment, training.run,
                                                               training.best_val_loss)}
    lines = ["## Sweeps", "", "Each swept context step's runs, best mean IG ratio first. Settings include those of "
             "the trained model each run uses.", ""]
    for step in swept:
        rows = summary[summary.run.str.split("/").str[0] == step].sort_values("ig_ratio", ascending=False)
        step_runs = [Run.load(results.OUTPUTS / e / r) for e, r in zip(rows.experiment, rows.run)]
        varying = results.varying_settings(step_runs)
        table = []
        for rank, ((_, row), run) in enumerate(zip(rows.iterrows(), step_runs), start=1):
            model_run = runs.set_index("run").loc[row.run, "model_run"]
            table.append({"#": rank, **{key: fmt(run.settings.get(key)) for key in varying},
                          f"IG ratio 0–{int(row.max_context)}": with_interval(row, "ig_ratio"),
                          "Spearman": fmt(row.spearman), "Accuracy": fmt(row.get("accuracy")),
                          "NLL": fmt(row.get("nll")), "Model's best val loss": fmt(best_loss.get(model_run), 4)})
        split = runs.set_index("run").loc[rows.run.iloc[0], "eval_split"]
        lines += [f"### {step} (on {split})", "", markdown_table(pd.DataFrame(table)), ""]
    return lines


def section_play(tables, order) -> list[str]:
    play = tables["play.csv"]
    if play.empty:
        return []
    play = play.assign(label=play.method).sort_values("run", key=lambda s: s.map(order), kind="stable")
    steps = shown_steps(sorted(play.n_selected.unique()), (0, 1, 2, 3, 4, 6, 8, 10))
    last = play.n_selected.max()
    lines = ["## Play: games where each method chooses its own questions", "",
             "**Method** says who chooses the questions: `model_ig` the run's elicitor, `random` uniformly at "
             "random, `oracle_ig` the exact information gain. Random and oracle choices don't depend on the "
             "elicitor, so their countries-left rows are shown once when every run gives the same.", "",
             "### Countries left by questions asked", ""]

    # Countries left: each run's own choices, then the reference methods
    wide = play.pivot_table(index=["run", "model", "method", "label"], columns="n_selected", values="n_consistent",
                            sort=False)[steps].reset_index()
    cells = {str(n): wide[n].map(lambda v: fmt(v, 1)).to_numpy() for n in steps}
    table = pd.DataFrame({"Run": wide.run, "Model": wide.model, "Method": wide.method, "label": wide.label, **cells})
    own = table[~table.Method.isin(REFERENCE_METHODS)]
    references = reference_rows(table[table.Method.isin(REFERENCE_METHODS)], [str(n) for n in steps])
    references = references.assign(Model=np.where(references.Run == "(every run)", "–", references.Model))
    lines += [markdown_table(pd.concat([own, references]).drop(columns="label")), ""]

    # Everything after the last question
    final = play[play.n_selected == last]
    runs = tables["runs.csv"].set_index("run")
    rows = [{"Run": row.run, "Model": row.model, **setting_columns(runs, row.run), "Method": row.method,
             "Countries left": with_interval(row, "n_consistent", digits=1),
             "Identified": with_interval(row, "identified", percent=True), "Top-1": fmt(row.get("top1")),
             "Accuracy": fmt(row.get("accuracy")), "NLL": fmt(row.get("nll")), "ECE²": fmt(row.get("ece2"))}
            for _, row in final.iterrows()]
    lines += [f"### After {last} questions", "",
              "Top-1 is the share of games where the elicitor ranks the true country first; accuracy, NLL and ECE² "
              "score its predictions of the held-out target questions.", "", markdown_table(pd.DataFrame(rows)), ""]
    return lines


def section_costs(tables, order) -> list[str]:
    costs = tables["costs.csv"]
    costs = costs[costs.method == "model_ig"] if not costs.empty else costs
    if costs.empty:
        return []
    rows = [{"Run": row.run, "Model": row.model, "s / game": seconds(row.s_per_game),
             "choosing (s / game)": seconds(row.select_s_per_game), "predicting (s / game)":
             seconds(row.target_s_per_game), "Setup (s)": seconds(row.setup_s), "Table (s)": seconds(row.table_s)}
            for _, row in costs.sort_values("run", key=lambda s: s.map(order)).iterrows()]
    return ["## Costs", "",
            "Time per game with the elicitor choosing (`model_ig`), and the one-time setup: the model load, plus "
            "the table for an elicitor that builds one (its time includes the load). GPUs differ between runs.",
            "", markdown_table(pd.DataFrame(rows)), ""]


def section_eval(tables, order) -> list[str]:
    evals = tables["eval.csv"]
    if evals.empty:
        return []
    last = evals[evals.n_selected == evals.groupby("run").n_selected.transform("max")]
    grouped = last.groupby(["model", "proportion", "method"], dropna=False, sort=False).accuracy
    rows = [{"Model": model, "Targets": fmt(proportion) if not pd.isna(proportion) else "all", "Method": method,
             "Accuracy": f"{group.mean():.3f} ± {group.std():.3f}" if len(group) > 1 else fmt(group.mean()),
             "Seeds": len(group)} for (model, proportion, method), group in grouped]
    return ["## Baseline eval", "", "Target accuracy after the last question; mean ± sd over seeds.", "",
            markdown_table(pd.DataFrame(rows)), ""]


def report(experiment: str, tables: dict[str, pd.DataFrame], description: str, planned_runs: list[str],
           missing: list[str]) -> str:
    """The markdown report of an experiment's tables."""
    runs = tables["runs.csv"]
    order = run_order(planned_runs)
    commits = sorted({c for c in runs.git_commit.dropna()} if "git_commit" in runs else set())
    finished = int((runs.status == "done").sum())
    lines = [f"# {experiment}", ""]
    if description:
        lines += [f"> {description}", ""]
    # Date the report by its newest run, not by when it was written, so rewriting unchanged results changes nothing
    latest = max((t for t in runs.get("finished", runs.started).dropna()), default="?")
    lines += [f"From `outputs/{experiment}/` ({finished} finished runs, the last on {str(latest)[:10]}) by "
              f"`make report EXP={experiment}`. Code version: "
              + (", ".join(f"`{c}`" for c in commits) if commits else "not recorded") + ".", ""]
    if missing:
        lines += ["**Not finished, so left out:** " + ", ".join(f"`{name}`" for name in missing), ""]
    elif planned_runs:
        lines += [f"All {len(planned_runs)} planned runs finished.", ""]
    lines += [f"Brackets are 95% bootstrap intervals over trials ({results.N_BOOT} resamples). These tables are "
              "rounded views of the CSVs in this folder; [the README](../README.md) describes their columns.", ""]
    for section in (section_training, section_selection, section_context, section_sweeps, section_play, section_costs, section_eval):
        lines += section(tables, order)
    return "\n".join(lines)


# --- Writing ---

def build(experiment: str) -> Path:
    """Write results/<experiment>/: every non-empty CSV table and REPORT.md."""
    out = RESULTS / experiment
    out.mkdir(parents=True, exist_ok=True)
    tables = collect(experiment)
    for name in COLUMNS:
        path = out / name
        if tables.get(name) is not None and not tables[name].empty:
            tables[name].convert_dtypes().to_csv(path, index=False, float_format="%.6g")   # whole numbers without ".0"
        elif path.exists():
            path.unlink()   # its runs are gone
    description, planned_runs, missing = planned(experiment)
    (out / "REPORT.md").write_text(report(experiment, tables, description, planned_runs, missing))
    return out


def write_index() -> None:
    """Write results/README.md: the reports present and what every CSV column means."""
    reports = sorted(path.parent.name for path in RESULTS.glob("*/REPORT.md"))
    lines = ["# Results", "", "Each experiment's numbers, rebuilt from its run folders by `make report EXP=<name>` "
             "(`make report` for all). `REPORT.md` holds readable tables; the CSVs hold every value, one row per "
             "run and step, and join on `run` to `runs.csv`. Do not edit them by hand.", "",
             "| Experiment | Description |", "| --- | --- |"]
    for name in reports:
        description, _, _ = planned(name)
        lines.append(f"| [{name}]({name}/REPORT.md) | {description.split('. ')[0].rstrip('.') or '–'} |")
    lines += ["", "## Columns", "", "Every CSV starts with " + ", ".join(f"`{k}` ({v})" for k, v in RUN_COLUMNS.items())
              + ".", ""]
    for name, columns in COLUMNS.items():
        lines += [f"### {name}", "", "| Column | Meaning |", "| --- | --- |"]
        lines += [f"| `{column}` | {meaning} |" for column, meaning in columns.items()] + [""]
    (RESULTS / "README.md").write_text("\n".join(lines))


def all_experiments() -> list[str]:
    return sorted(path.name for path in results.OUTPUTS.iterdir()
                  if path.is_dir() and path.name not in SKIPPED and any(path.rglob("run_info.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="*", help="folders under outputs/ (default: all but smoke)")
    args = parser.parse_args()
    for experiment in args.experiments or all_experiments():
        if not (results.OUTPUTS / experiment).is_dir():
            print(f"no runs under outputs/{experiment}/, skipped")
            continue
        out = build(experiment)
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/REPORT.md")
    write_index()


if __name__ == "__main__":
    main()
