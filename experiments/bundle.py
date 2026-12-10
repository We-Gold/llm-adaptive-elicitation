import datetime
import os
import random
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from experiments import decisions, results
from experiments.paths import ROOT
from experiments.tracking import git_commit

EXPERIMENTS = ["training_format", "tune_lr", "label_smoothing", "main", "rule"]
SETTINGS = {"new_questions": "new questions", "new_countries": "new countries"}
SIZES = {"llama1b": "1B", "llama8b": "8B"}
APPROACHES = {"explicit": "Explicit", "implicit": "Implicit", "sequence": "Sequence"}
RESULTS = ROOT / "results"
RAW_FILES = ("results.jsonl", "metrics.csv", "metrics.jsonl", "config.yaml", "run_info.json")
# Figures that don't change with the test setting: exported once, without a setting suffix
SETTING_FREE = {"fig_rule", "fig_training", "table_rule", "table_format", "table_lr", "table_smoothing", "table_hparams",
                "table_reproduction"}
NOTEBOOK = ROOT / "notebooks" / "presentation_figures.py"
WORKSPACE = ROOT / "figures"
COLLECTION = "results"
# Example games: the first few games of main's seed-0 models in each setting, at this size
EXAMPLE_SIZE, EXAMPLE_GAMES = "llama8b", 2


def table(experiment: str, name: str) -> pd.DataFrame:
    """Read one of an experiment's result CSVs."""
    return pd.read_csv(RESULTS / experiment / name)


def markdown(rows: list[dict]) -> str:
    """Render rows as a GitHub markdown table and return its text."""

    # Right-align columns of numbers, left-align text
    frame = pd.DataFrame(rows)
    numeric = [all(re.fullmatch(r"[-–\d.,%()→ ]+", str(v)) for v in frame[c]) for c in frame.columns]

    # Write the header, the alignment row and one row per table row
    lines = ["| " + " | ".join(frame.columns) + " |",
             "| " + " | ".join("---:" if n else "---" for n in numeric) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]

    return "\n".join(lines)


def spread(values, digits=2, percent=False) -> str:
    """Format the mean over seeds, with their range when there are several and it shows: 0.68 (0.63–0.75)."""

    values = [v for v in values if pd.notna(v)]

    # Show a dash when no seed has a value
    if not values:
        return "–"

    f = (lambda v: f"{v:.0%}") if percent else (lambda v: f"{v:.{digits}f}")
    mean = sum(values) / len(values)

    # Drop the range when there is one seed or its ends round to the same text
    if len(values) == 1 or f(min(values)) == f(max(values)):
        return f(mean)

    return f"{f(mean)} ({f(min(values))}–{f(max(values))})"


# Each model is an approach under a rule for choosing questions; sequence with Wang et al.'s target-directed rule is
# their full method
MODELS = {("explicit", "country_ig"): "Explicit", ("implicit", "country_ig"): "Implicit",
          ("sequence", "country_ig"): "Sequence", ("sequence", "target_ig"): "Wang et al."}


def model_rows(frame: pd.DataFrame):
    """Yield (label, rows) for each size and model that has rows, in a fixed order."""

    rules = frame["rule"] if "rule" in frame else pd.Series("country_ig", index=frame.index)

    # Walk the sizes and models in display order
    for size, size_label in SIZES.items():
        for (approach, rule), label in MODELS.items():
            rows = frame[(frame.backbone == size) & (frame.approach == approach) & (rules == rule)]

            # Yield only the models that have runs
            if not rows.empty:
                yield f"{label} ({size_label})", rows


def reference(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the exact reference's rows (under the country rule)."""

    rules = frame["rule"] if "rule" in frame else pd.Series("country_ig", index=frame.index)

    return frame[(frame.approach == "exact") & (rules == "country_ig")]


# --- The README's tables ---

def table_setup() -> str:
    """Return the markdown table of each approach's training format, learning rate per size, and label smoothing."""

    train = table("main", "training.csv")
    rows = []

    # Add one row per approach, read from its training configs
    for approach, label in APPROACHES.items():
        # Read the configs of main's seed-0 training runs of this approach
        cfgs = {size: yaml.safe_load((results.OUTPUTS / run / "config.yaml").read_text())
                for size in SIZES for run in train[(train.backbone == size) & (train.approach == approach)
                                                   & (train.seed == 0)].run}
        any_cfg = next(iter(cfgs.values()))["approach"]

        rows.append({"Approach": label, "Training format": any_cfg["format"],
                     **{f"Learning rate ({SIZES[size]})": f"{cfg['approach']['lr']:.0e}".replace("e-0", "e-") for size, cfg in cfgs.items()},
                     "Label smoothing": f"{any_cfg['label_smoothing']:g}"})

    return markdown(rows)


def table_context() -> str:
    """Return the markdown table of each model's IG ratio and Spearman correlation per setting, with random choice for
    reference."""

    summary = table("main", "context_summary.csv")
    rows = []

    # Add one row per model, with each setting's IG ratio then Spearman
    for label, runs in model_rows(summary):
        row = {"Model": label, "Seeds": runs.seed.nunique()}

        # Add the IG ratio in each setting
        for setting, name in SETTINGS.items():
            row[f"IG ratio, {name}"] = spread(runs[runs.setting == setting].ig_ratio)

        # Add the Spearman correlation in each setting
        for setting, name in SETTINGS.items():
            row[f"Spearman, {name}"] = spread(runs[runs.setting == setting].spearman)

        rows.append(row)

    # Add random choice, which the exact runs score as their random_ratio
    random_choice = reference(summary)
    rows.append({"Model": "Random choice", "Seeds": random_choice.seed.nunique(),
                 **{f"IG ratio, {name}": spread(random_choice[random_choice.setting == s].random_ratio)
                    for s, name in SETTINGS.items()},
                 **{f"Spearman, {name}": "0" for name in SETTINGS.values()}})

    return markdown(rows)


def table_play() -> str:
    """Return the markdown table of countries left and games identified after the last question, per model and setting,
    with random and exact questions for reference."""

    play = table("main", "play.csv")
    last = play[play.n_selected == play.n_selected.max()]
    models = last[last.chooser == "model"]
    rows = []

    # Add one row per model, with each setting's countries left then games identified
    for label, runs in model_rows(models):
        row = {"After 10 questions": label, "Seeds": runs.seed.nunique()}

        # Add the countries left in each setting
        for setting, name in SETTINGS.items():
            row[f"Countries left, {name}"] = spread(runs[runs.setting == setting].n_consistent, 1)

        # Add the share of games identified in each setting
        for setting, name in SETTINGS.items():
            row[f"Identified, {name}"] = spread(runs[runs.setting == setting].identified, percent=True)

        rows.append(row)

    # Add the exact runs' random and exact choosers
    for chooser, label in (("random", "Random questions"), ("model", "Exact (best possible)")):
        refs = reference(last)
        refs = refs[refs.chooser == chooser]
        rows.append({"After 10 questions": label, "Seeds": refs.seed.nunique(),
                     **{f"Countries left, {name}": spread(refs[refs.setting == s].n_consistent, 1)
                        for s, name in SETTINGS.items()},
                     **{f"Identified, {name}": spread(refs[refs.setting == s].identified, percent=True)
                        for s, name in SETTINGS.items()}})

    return markdown(rows)


def table_targets() -> str:
    """Return the markdown table of each model's target AUROC after its own questions, with no questions, after exact
    questions, and with the country known."""

    play, known = table("main", "play.csv"), table("main", "known_country.csv")
    last_step = play.n_selected.max()
    rows = []

    # Add one row per model, with its target AUROC under each condition and setting
    for label, runs in model_rows(play):
        # Score the targets after the model's own questions
        row = {"Target AUROC": label}

        # Add the AUROC after the model's own questions in each setting
        for setting, name in SETTINGS.items():
            here = runs[runs.setting == setting]
            row[f"Own 10 questions, {name}"] = spread(
                here[(here.chooser == "model") & (here.n_selected == last_step)].auroc)

        # Score the rest, which don't depend on the rule, so Wang et al. would repeat Sequence's numbers
        same_model = runs.rule.iloc[0] != "country_ig"

        # Add the no-question, exact-question and known-country AUROC in each setting
        for setting, name in SETTINGS.items():
            here = runs[runs.setting == setting]
            row[f"No questions, {name}"] = "–" if same_model else spread(
                here[(here.chooser == "model") & (here.n_selected == 0)].auroc)
            row[f"10 exact questions, {name}"] = "–" if same_model else spread(
                here[(here.chooser == "exact") & (here.n_selected == last_step)].auroc)
            approach, size = runs.approach.iloc[0], runs.backbone.iloc[0]
            k = known[(known.approach == approach) & (known.backbone == size) & (known.setting == setting)]
            row[f"Country known, {name}"] = spread(k.auroc) if len(k) and not same_model else "–"

        rows.append(row)

    return markdown(rows)


def table_cost() -> str:
    """Return the markdown table of each model's seconds per game (setup included), setup per game, and forward passes
    per game."""

    # Cost every run as if from scratch: the setup or table, plus every game
    costs = table("main", "costs.csv")
    costs = costs[costs.chooser == "model"].copy()
    costs["whole"] = costs[["setup_s", "table_s"]].max(axis=1) + costs.n_trials * costs.s_per_game

    rows = []

    # Add one row per model with its time and forward passes per game
    for label, runs in model_rows(costs):
        rows.append({"Model": label, "Seconds per game": f"{(runs.whole / runs.n_trials).mean():.2g}",
                     "Setup, spread over the games": f"{(runs[['setup_s', 'table_s']].max(axis=1) / runs.n_trials).mean():.2g}",
                     "Forward passes per game": f"{runs.passes_per_game.mean():,.0f}"})

    return markdown(rows)


def table_rule() -> str:
    """Return the markdown table comparing the country and target rules for each approach: the game's outcome, target
    AUROC and seconds per game."""

    play, costs = table("rule", "play.csv"), table("rule", "costs.csv")
    last = play[(play.chooser == "model") & (play.n_selected == play.n_selected.max())]
    rows = []

    # Add one row per approach and rule that has a run
    for approach, label in {**APPROACHES, "exact": "Exact"}.items():
        for rule, rule_label in (("country_ig", "country"), ("target_ig", "target (Wang et al.)")):
            p = last[(last.approach == approach) & (last.rule == rule)]
            c = costs[(costs.approach == approach) & (costs.rule == rule) & (costs.chooser == "model")]

            # Skip the approach and rule pairs that weren't run
            if p.empty:
                continue

            p, c = p.iloc[0], c.iloc[0]
            rows.append({"Model": label, "Rule": rule_label, "Countries left": f"{p.n_consistent:.1f}",
                         "Identified": f"{p.identified:.0%}", "Target AUROC": f"{p.auroc:.2f}",
                         "Seconds per game": f"{c.s_per_game:.2g}"})

    return markdown(rows)


TABLES = {"setup": table_setup, "context": table_context, "play": table_play, "targets": table_targets,
          "cost": table_cost, "rule": table_rule}


def readme(commit: str) -> str:
    """Fill the markers of docs/bundle_readme.md with the build's version, the tables and the figure links, and
    return the README's text."""

    # Stamp the code version and build date
    text = (ROOT / "docs" / "bundle_readme.md").read_text()
    built = f"Code version `{commit}`, built {datetime.date.today().isoformat()}."
    text = text.replace("{{built}}", built)

    # Fill in the tables
    for name, make in TABLES.items():
        text = text.replace(f"{{{{table:{name}}}}}", make())

    # Link each figure, in the new-questions setting with a link to new countries
    for figure in ("fig_ig_ratio", "fig_play", "fig_entity_scaling", "fig_spearman", "fig_cost", "fig_rule"):
        suffix = "" if figure in SETTING_FREE else "_new_questions"
        text = text.replace(f"{{{{figure:{figure}}}}}",
                            f"![{figure}](figures/{figure}{suffix}.png)" + ("" if figure in SETTING_FREE else
                            f" ([new countries](figures/{figure}_new_countries.png))"))

    # Fail on any marker left unfilled, so the README never ships with one
    if "{{" in text:
        raise ValueError(f"docs/bundle_readme.md has a marker this script doesn't fill: {text[text.index('{{'):][:40]}")

    return text


# --- Example games ---

def replay_targets(run: results.Run) -> dict[int, list[int]]:
    """Return the target questions of each game of a play run, by replaying its seeded draws (results.jsonl records
    only their answers)."""

    from experiments.bank import CountryBank
    from experiments.play import trial_questions
    from experiments.settings import setting_parts

    # Find the run's questions and countries, shuffled as the run shuffled them
    cfg, bank = run.cfg, CountryBank.load()
    countries_part, questions_part = setting_parts(cfg["setting"], cfg["eval_split"])
    questions = bank.split(**cfg["split"])[questions_part]
    countries = list(bank.split_countries(**cfg["split"])[countries_part])
    rng = random.Random(cfg["seed"])
    rng.shuffle(countries)

    targets = {}

    # Replay each game's draws in order, so the random state matches the run's
    for trial in range(cfg["n_trials"]):
        known = trial_questions(bank, countries[trial % len(countries)], questions, cfg["max_questions"], rng)
        targets[trial] = rng.sample(known, cfg["n_targets"])
        rng.random()

    return targets


def examples() -> str:
    """Return the text of examples/games.md: the first games of main's seed-0 models in each setting, each model's
    questions side by side, then its target predictions before and after."""

    from experiments.bank import CountryBank

    bank = CountryBank.load()
    play_root = results.OUTPUTS / "main" / "play" / EXAMPLE_SIZE
    lines = ["# Example games", "",
             f"The first {EXAMPLE_GAMES} test games in each setting, played by the Llama-3.1-8B models (seed 0). Each "
             "column is one model choosing its own 10 questions; **Exact** chooses the best possible question. Each "
             "cell is the question, the hidden country's answer, and how many countries are still consistent "
             "(of 195). Then each model's P(yes) for the 5 target questions, before any question → after 10.", ""]

    # Write the example games of each setting
    for setting, name in SETTINGS.items():
        # Load each model's games in this setting and replay their targets
        runs = {label: results.Run.load(play_root / approach / "seed0" / setting / rule)
                for (approach, rule), label in MODELS.items()
                if (play_root / approach / "seed0" / setting / rule / "run_info.json").exists()}
        games = {label: run.read_trials() for label, run in runs.items()}
        targets = replay_targets(next(iter(runs.values())))

        # Write each example game: its questions, then its target predictions
        for trial in range(EXAMPLE_GAMES):
            first = games["Explicit"]
            country = first[first.trial == trial].country.iloc[0]
            lines += [f"## {name.capitalize()}, game {trial + 1}: the hidden country is "
                      f"{bank.countries.loc[country, 'name']}", ""]

            # Collect each model's questions, and the exact chooser's (the same in every run)
            columns = {label: g[(g.trial == trial) & (g.chooser == "model")] for label, g in games.items()}
            columns["Exact"] = first[(first.trial == trial) & (first.chooser == "exact")]
            asked = {label: steps.sort_values("n_selected") for label, steps in columns.items()}
            n_steps = min(len(steps) for steps in asked.values()) - 1

            rows = []

            # Add one row per question step, with each model's question side by side
            for step in range(n_steps):
                row = {"#": step + 1}

                # Add each model's question, answer and countries left at this step
                for label, steps in asked.items():
                    now, after = steps.iloc[step], steps.iloc[step + 1]
                    answer = "yes" if bank.answers[bank.countries.index.get_loc(country), int(now.asked)] == 1 else "no"
                    row[label] = f"{bank.question_text(int(now.asked))} **{answer}** → {int(after.n_consistent)}"

                rows.append(row)

            lines += [markdown(rows), ""]

            # Show each model's target predictions before and after its questions
            rows = []
            truth = columns["Explicit"].sort_values("n_selected").iloc[0].truth

            # Add one row per target question, with each model's prediction before and after
            for i, target in enumerate(targets[trial]):
                row = {"Target question": bank.question_text(target), "Answer": "yes" if truth[i] else "no"}

                # Add each model's P(yes) before and after its questions
                for label in runs:
                    steps = asked[label]
                    row[label] = f"{steps.iloc[0].p_yes[i]:.2f} → {steps.iloc[-1].p_yes[i]:.2f}"

                rows.append(row)

            lines += ["Target predictions, P(yes):", "", markdown(rows), ""]

    return "\n".join(lines)


# --- Figures ---

def export_figures(out: Path, notebook: bool = True) -> None:
    """Export every fig_* and table_* of the presentation notebook to out as PNG and SVG, once per test setting (the
    figures that don't depend on it once), and the notebook as one HTML page."""

    out.mkdir(parents=True, exist_ok=True)

    # Save the figures in a separate process per setting, each with its FIGURE_SETTING
    for setting in SETTINGS:
        env = {**os.environ, "FIGURE_SETTING": setting}
        subprocess.run([sys.executable, "-m", "experiments.bundle", "--figures", setting, str(out)], env=env,
                       check=True, cwd=ROOT)

    # Stop here when only the figures are wanted
    if not notebook:
        return

    # Export the notebook as one HTML page, in the new-questions setting
    subprocess.run(["marimo", "export", "html", str(NOTEBOOK), "-o", str(out / "notebook.html")], check=True,
                   cwd=ROOT, env={**os.environ, "FIGURE_SETTING": "new_questions"},
                   stdout=subprocess.DEVNULL)


def save_figures(setting: str, out: Path) -> None:
    """Run the notebook (in its FIGURE_SETTING) and save its figures for this setting to out."""

    # Run the notebook and collect its definitions
    sys.path.insert(0, str(NOTEBOOK.parent))
    import importlib
    _, defs = importlib.import_module(NOTEBOOK.stem).app.run()

    # Save each figure the notebook defines
    for name, chart in defs.items():
        # Skip what isn't a figure, and the setting-free figures after the first setting
        if not name.startswith(("fig_", "table_")):
            continue

        # Skip the setting-free figures after the first setting
        if name in SETTING_FREE and setting != next(iter(SETTINGS)):
            continue

        # Name the figure file after its setting
        stem = name if name in SETTING_FREE else f"{name}_{setting}"

        # Write each format, the PNG at double scale
        for kind in ("png", "svg"):
            chart.save(str(out / f"{stem}.{kind}"), **({"scale_factor": 2} if kind == "png" else {}))


def to_workspace(figures: Path) -> None:
    """Copy each exported SVG into the figures workspace as an external figure (src/<slug>/figure.svg), register it
    in the results collection, and remove results figures the notebook no longer makes. Titles edited in the
    registry are kept."""

    import json

    config_path = WORKSPACE / "figures.config.json"
    config = json.loads(config_path.read_text())
    registry = config.setdefault("figures", {})
    slugs = set()

    # Copy and register each exported figure
    for svg in sorted(figures.glob("*.svg")):
        # Copy the SVG into its figure folder, unless an HTML figure already has that name
        slug = svg.stem.replace("_", "-")
        slugs.add(slug)
        folder = WORKSPACE / "src" / slug

        # Refuse to overwrite an HTML figure of the same name
        if (folder / "index.html").exists():
            raise ValueError(f"figures/src/{slug} is an HTML figure; rename the notebook's {svg.stem}")

        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(svg, folder / "figure.svg")

        # Register it in the results collection, keeping an edited title
        entry = registry.setdefault(slug, {"title": svg.stem, "tags": [], "status": "draft"})
        entry["collection"] = COLLECTION

    # Remove the results figures the notebook no longer makes
    for slug, entry in list(registry.items()):
        if entry.get("collection") == COLLECTION and slug not in slugs:
            shutil.rmtree(WORKSPACE / "src" / slug, ignore_errors=True)
            del registry[slug]

    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"copied {len(slugs)} figures to figures/src/ (make figures-export for PDFs)")


# --- Assembling ---

def build(out_dir: Path) -> Path:
    """Assemble the results bundle in out_dir: figures, README, example games, experiments, raw runs, data and
    docs. Write it as a folder and a zip, and return the zip's path."""

    # Start a fresh folder named by the code version
    state = git_commit()
    commit = (state.commit or "unknown")[:7] + ("-dirty" if state.dirty else "")
    root = out_dir / f"results-{commit}"

    # Clear any earlier build of this version
    if root.exists():
        shutil.rmtree(root)

    root.mkdir(parents=True)

    # Export the figures, and copy them into the figures workspace
    print("figures ...")
    export_figures(root / "figures")
    to_workspace(root / "figures")

    # Write the README and the example games
    print("README and examples ...")
    (root / "README.md").write_text(readme(commit))
    (root / "examples").mkdir()
    (root / "examples" / "games.md").write_text(examples())

    # Copy each experiment's results and file, and its runs' raw files
    print("experiments and raw runs ...")
    (root / "experiments").mkdir()
    shutil.copy(RESULTS / "README.md", root / "experiments" / "README.md")

    # Copy each experiment's results, experiment file and raw runs
    for name in EXPERIMENTS:
        shutil.copytree(RESULTS / name, root / "experiments" / name)
        shutil.copy(decisions.EXPERIMENTS / f"{name}.yaml", root / "experiments" / name / "experiment.yaml")

        # Copy the raw files of each of its runs
        for run_info in (results.OUTPUTS / name).rglob("run_info.json"):
            run_dir = run_info.parent
            target = root / "raw" / run_dir.relative_to(results.OUTPUTS)
            target.mkdir(parents=True, exist_ok=True)

            # Copy the raw files this run has
            for file in RAW_FILES:
                if (run_dir / file).exists():
                    shutil.copy(run_dir / file, target / file)

    # Copy the dataset and the docs
    (root / "data").mkdir()

    # Copy the questions and answers tables
    for file in ("questions.csv", "answers.csv"):
        shutil.copy(ROOT / "data" / "processed_data" / "countries" / file, root / "data" / file)

    (root / "docs").mkdir()

    # Copy the docs that explain the data, training and evaluation
    for doc in ("dataset.md", "training.md", "evaluation.md", "baseline.md", "experiments.md"):
        shutil.copy(ROOT / "docs" / doc, root / "docs" / doc)

    # Zip the folder
    archive = out_dir / f"results-{commit}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add every file of the bundle folder, with paths relative to out_dir
        for path in sorted(root.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(out_dir))

    return archive


def main():
    """Build the results bundle in dist/; with --figures, save one setting's figures (export_figures runs this);
    with --workspace, only refresh the figures workspace."""

    # Save one setting's figures when export_figures calls this as a subprocess
    if sys.argv[1:2] == ["--figures"]:
        save_figures(sys.argv[2], Path(sys.argv[3]))
        return

    # Only refresh the figures workspace, from figures exported to a temporary folder
    if sys.argv[1:2] == ["--workspace"]:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            export_figures(Path(tmp), notebook=False)
            to_workspace(Path(tmp))

        return

    archive = build(ROOT / "dist")
    print(f"wrote {archive.relative_to(ROOT)} ({archive.stat().st_size / 1e6:.0f} MB); unzipped in "
          f"{archive.with_suffix('').relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
