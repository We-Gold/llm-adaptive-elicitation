import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    return alt, mo, np, pd


@app.cell
def _(mo):
    mo.md(r"""
    # How inference time scales with dataset size

    This notebook projects how long a countries play run takes with each elicitor as the
    dataset grows. It counts the LLM forward passes and padded tokens each elicitor needs,
    then turns tokens into seconds with the throughput measured in the play runs under
    `outputs/`: every play run records its passes, padded tokens and time in `run_info.json`.

    | elicitor | LLM passes | grows with |
    |---|---|---|
    | **explicit** | $C \times Q$, once, to fill the country × question table; then exact Bayes with no LLM calls | countries × questions |
    | **implicit** | $n$ per question asked, one per remaining candidate | questions × trials |
    | **sequence** | $k + n(1 + 2k)$ per question asked: each target now, each candidate, and each target after each simulated answer | questions × targets × trials |

    $C$ is the number of countries, $Q$ the number of questions, $k$ the number of target
    questions per trial and $n$ the number of candidate questions left. Implicit and
    sequence also predict the $k$ targets before every question, for each of the 3 play
    methods (random, model IG, exact IG).

    A prompt's length grows with the history: about $a + b\,h$ padded tokens after $h$
    answered questions. $a$ and $b$ are fitted to the measured token totals below.
    """)
    return


@app.cell
def _(pd):
    import json
    import re
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    MODEL_NAMES = {"llama1b": "1B", "llama8b": "8B"}
    ELICITORS = ["explicit", "implicit", "sequence"]

    def config_value(text, pattern):
        """Read one value from a saved config.yaml (OmegaConf's plain YAML), without needing a YAML parser."""

        match = re.search(pattern, text, re.MULTILINE)

        return match.group(1) if match else None

    def measured_run(info_path):
        """Read one finished play run's recorded costs into a row, or return None for other runs and runs from before
        costs were recorded."""

        info = json.loads(info_path.read_text())
        costs = info.get("costs")

        # Skip runs that are not finished play runs of a known elicitor with recorded costs
        if info.get("kind") != "play" or info.get("status") != "done" or not costs or info.get("model") not in ELICITORS:
            return None

        # Find the backbone through the training run the elicitor was loaded from
        run_dir = info_path.parent
        config = (run_dir / "config.yaml").read_text()
        train_dir = config_value(config, r"^elicitor:\n(?:  .*\n)*?  run_dir: (\S+)")
        backbone = config_value((ROOT / train_dir / "config.yaml").read_text(), r"^backbone:\n  name: (\S+)")

        # Implicit scores every candidate at the first step, which counts the candidates per trial
        steps = pd.read_csv(run_dir / "metrics.csv")
        first = steps[(steps.method == "model_ig") & (steps.n_selected == 0)]
        table, game = costs.get("elicitor_setup") or {}, costs["game"]

        # Record the run's settings and costs
        return {
            "run": f"{run_dir.parent.name}/{run_dir.name}", "elicitor": info["model"],
            "model": MODEL_NAMES.get(backbone, backbone), "gpu": info.get("gpu"), "started": info["started"],
            "trials": info["n_trials"], "trial_length": info["trial_length"],
            "targets": int(config_value(config, r"^n_targets: (\d+)")),
            "setup_s": costs["setup"]["seconds"], "game_s": game["seconds"], "game_passes": game["passes"],
            "game_tokens": game["padded_tokens"], "table_passes": table.get("passes"),
            "table_tokens": table.get("padded_tokens"), "table_s": table.get("seconds"),
            "table_cached": table.get("cached"),
            "first_candidates": first.select_passes.mean() if info["model"] == "implicit" else None,
        }

    # Collect every measured run, latest first
    runs = pd.DataFrame([row for path in sorted((ROOT / "outputs").rglob("run_info.json"))
                         if (row := measured_run(path)) is not None])

    # Put the latest runs first
    if not runs.empty:
        runs = runs.sort_values("started", ascending=False, ignore_index=True)

    return ELICITORS, runs


@app.cell
def _(mo, runs):
    mo.stop(runs.empty, mo.md("**No play runs with recorded costs under `outputs/` yet.** Run `make experiment` first."))

    gpu = mo.ui.dropdown(["latest run of each", *sorted(runs.gpu.dropna().unique())], value="latest run of each",
                         label="Calibrate from runs on")

    mo.vstack([
        mo.md(f"""
    ## Measured runs

    Every finished play run that recorded its costs ({len(runs)} found). The projection takes, for each model and
    elicitor, the latest run on the GPU chosen here, so runs on faster GPUs don't mix with slower ones.
    """),
        gpu,
        runs[["run", "model", "elicitor", "gpu", "started", "setup_s", "game_s", "game_passes", "game_tokens",
              "table_passes", "table_s"]],
    ])

    return (gpu,)


@app.cell
def _(ELICITORS, gpu, pd, runs):
    BASE_COUNTRIES = 195  # countries in the dataset
    PLAY_METHODS = 3  # random, model IG, exact IG: each records target predictions
    MODELS = sorted(runs.model.unique())

    def pick(model, elicitor):
        """Return the latest run of this model and elicitor, on the chosen GPU when there is one, or None."""

        rows = runs[(runs.model == model) & (runs.elicitor == elicitor)]
        on_gpu = rows[rows.gpu == gpu.value]
        rows = on_gpu if len(on_gpu) else rows

        return rows.iloc[0] if len(rows) else None

    # Pick the run that calibrates each model and elicitor
    picked = {(m, e): pick(m, e) for m in MODELS for e in ELICITORS}
    found = [run for run in picked.values() if run is not None]

    # Read the game's settings, and the dataset's size, from the runs
    BASE_TRIALS, BASE_TRIAL_LENGTH, BASE_TARGETS = (int(found[0][key]) for key in ("trials", "trial_length", "targets"))
    tables = [run for run in found if run.elicitor == "explicit"]
    BASE_QUESTIONS = round(tables[0].table_passes / BASE_COUNTRIES) if tables else 102
    candidates = [run.first_candidates for run in found if run.elicitor == "implicit"]
    KNOWN_FRACTION = (sum(candidates) / len(candidates) + BASE_TARGETS) / BASE_QUESTIONS if candidates else 0.99
    EXPLICIT_PASSES = BASE_COUNTRIES * BASE_QUESTIONS

    # Measure padded tokens over a whole run: the table for explicit, the game (all 3 methods) for the others.
    # Take explicit's tokens from its table run
    MEASURED_TOKENS = {"explicit": tables[0].table_tokens if tables else None}

    # Average the game tokens of the implicit and sequence runs, which don't depend on the model
    for _e in ("implicit", "sequence"):
        _totals = [run.game_tokens for run in found if run.elicitor == _e]
        MEASURED_TOKENS[_e] = sum(_totals) / len(_totals) if _totals else None

    MODEL_LOAD_S = {}

    # Average each model's load time over its implicit and sequence runs
    for _m in MODELS:
        _loads = [picked[(_m, e)].setup_s for e in ("implicit", "sequence") if picked[(_m, e)] is not None]
        MODEL_LOAD_S[_m] = sum(_loads) / len(_loads) if _loads else 0.0

    # Measure padded tokens per second. Explicit's comes from its table (time less the model load); a missing run
    # borrows another elicitor's throughput for the same model
    THROUGHPUT, sources = {}, []

    # Measure each model's throughput per elicitor, then fill in the gaps
    for _m in MODELS:
        THROUGHPUT[_m] = {}

        # Divide each run's padded tokens by the time they took
        for _e in ELICITORS:
            _run = picked[(_m, _e)]

            # Skip elicitors with no run for this model
            if _run is None:
                continue

            # Time explicit by its table, less the model load, and the others by their game
            if _e == "explicit":
                if _run.table_s:
                    THROUGHPUT[_m][_e] = _run.table_tokens / max(_run.table_s - MODEL_LOAD_S[_m], 1e-9)
            else:
                THROUGHPUT[_m][_e] = _run.game_tokens / _run.game_s

        # Fill in missing elicitors from another one, and note where each throughput came from
        for _e in ELICITORS:
            _note = "measured"

            # Borrow another elicitor's throughput when this one has no run
            if _e not in THROUGHPUT[_m]:
                _donor = next(e for e in ("implicit", "sequence", "explicit") if e in THROUGHPUT[_m])
                THROUGHPUT[_m][_e], _note = THROUGHPUT[_m][_donor], f"no run: borrowed from {_donor}"

            _run = picked[(_m, _e)]
            sources.append({"model": _m, "elicitor": _e, "run": None if _run is None else _run.run,
                            "gpu": None if _run is None else _run.gpu,
                            "tokens/s": round(THROUGHPUT[_m][_e]), "throughput": _note})

    # Time explicit's game loop, which is Bayes and exact IG, per trial at the measured size
    BAYES_S_PER_TRIAL = tables[0].game_s / tables[0].trials if tables else 0.03

    MEASURED_SECONDS = {}

    # Sum each measured run's setup, game and cached table time, to check the projection against
    for (_m, _e), _run in picked.items():
        if _run is not None:
            _table = _run.table_s if _run.table_cached and _run.table_s else 0
            MEASURED_SECONDS[(_e, _m)] = _run.setup_s + _run.game_s + _table

    throughput_sources = pd.DataFrame(sources)
    COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # fixed categorical order: blue, orange, aqua

    return (
        BASE_COUNTRIES,
        BASE_QUESTIONS,
        BASE_TARGETS,
        BASE_TRIALS,
        BASE_TRIAL_LENGTH,
        BAYES_S_PER_TRIAL,
        COLORS,
        EXPLICIT_PASSES,
        KNOWN_FRACTION,
        MEASURED_SECONDS,
        MEASURED_TOKENS,
        MODELS,
        MODEL_LOAD_S,
        PLAY_METHODS,
        THROUGHPUT,
        throughput_sources,
    )


@app.cell
def _(PLAY_METHODS):
    def trial_counts(elicitor, n_candidates, n_targets, trial_length):
        """Count the passes in one trial and the sum of history lengths over those passes, and return both.

        Padded tokens are then a * passes + b * history_sum.
        """

        passes = history_sum = 0
        steps = min(trial_length, n_candidates)

        # Count the target predictions before each question and after the last one, for every play method
        for h in range(steps + 1):
            passes += PLAY_METHODS * n_targets
            history_sum += PLAY_METHODS * n_targets * h

        # Count the passes that score the candidates before each question
        for h in range(steps):
            n = n_candidates - h

            # Add the scoring passes of the LLM elicitors; explicit scores from its table
            if elicitor == "implicit":
                passes += n
                history_sum += n * h
            elif elicitor == "sequence":
                passes += n_targets + n + 2 * n_targets * n
                history_sum += (n_targets + n) * h + 2 * n_targets * n * (h + 1)

        return passes, history_sum

    return (trial_counts,)


@app.cell
def _(
    BASE_QUESTIONS,
    BASE_TARGETS,
    BASE_TRIALS,
    BASE_TRIAL_LENGTH,
    EXPLICIT_PASSES,
    KNOWN_FRACTION,
    MEASURED_TOKENS,
    mo,
    np,
    trial_counts,
):
    # Fit tokens-per-pass a + b*h to the implicit and sequence token totals
    _n = round(BASE_QUESTIONS * KNOWN_FRACTION) - BASE_TARGETS
    mo.stop(None in (MEASURED_TOKENS["implicit"], MEASURED_TOKENS["sequence"]),
            mo.md("**The fit needs a finished implicit and sequence run with recorded costs.**"))

    _rows = [trial_counts(e, _n, BASE_TARGETS, BASE_TRIAL_LENGTH) for e in ("implicit", "sequence")]
    _y = [MEASURED_TOKENS["implicit"] / BASE_TRIALS, MEASURED_TOKENS["sequence"] / BASE_TRIALS]
    TOKENS_BASE, TOKENS_PER_TURN = np.linalg.solve(np.array(_rows, float), _y)

    # Average explicit's tokens per pass: each prompt holds one country and one question, with no history
    EXPLICIT_TOKENS_PER_PASS = (MEASURED_TOKENS["explicit"] or 0.51e6) / EXPLICIT_PASSES

    return EXPLICIT_TOKENS_PER_PASS, TOKENS_BASE, TOKENS_PER_TURN


@app.cell
def _(
    BASE_COUNTRIES,
    BASE_QUESTIONS,
    BASE_TRIAL_LENGTH,
    BAYES_S_PER_TRIAL,
    EXPLICIT_TOKENS_PER_PASS,
    KNOWN_FRACTION,
    MODEL_LOAD_S,
    THROUGHPUT,
    TOKENS_BASE,
    TOKENS_PER_TURN,
    trial_counts,
):
    def project(elicitor, model, countries, questions, n_targets, trial_length, trials, table_cached=False):
        """Project the passes, padded tokens and seconds of one play run, and return them with the setup and loop
        split."""

        n_candidates = max(round(questions * KNOWN_FRACTION) - n_targets, 0)
        load = MODEL_LOAD_S[model]

        # Cost explicit by its table and Bayes loop, and the others by their LLM passes
        if elicitor == "explicit":
            # Fill the table once, unless it is cached
            passes = 0 if table_cached else countries * questions
            tokens = passes * EXPLICIT_TOKENS_PER_PASS
            # Bayes and exact IG work over countries x candidates at each step
            size = (countries * questions * trial_length) / (BASE_COUNTRIES * BASE_QUESTIONS * BASE_TRIAL_LENGTH)
            loop = trials * BAYES_S_PER_TRIAL * size
            setup = load + tokens / THROUGHPUT[model]["explicit"]
        else:
            per_trial, history_sum = trial_counts(elicitor, n_candidates, n_targets, trial_length)
            passes = trials * per_trial
            tokens = trials * (TOKENS_BASE * per_trial + TOKENS_PER_TURN * history_sum)
            loop = tokens / THROUGHPUT[model][elicitor]
            setup = load

        total = setup + loop

        return {"passes": passes, "tokens": tokens, "setup_s": setup, "loop_s": loop, "total_s": total,
                "per_trial_s": total / trials if trials else float("nan")}

    def duration(seconds):
        """Format seconds as a short human-readable duration, in the largest unit that fits."""

        # Use the largest unit the duration fills
        for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
            if seconds >= size:
                return f"{seconds / size:.1f} {unit}"

        return f"{seconds:.1f} s"

    return duration, project


@app.cell
def _(
    BASE_QUESTIONS,
    BASE_TARGETS,
    BASE_TRIALS,
    BASE_TRIAL_LENGTH,
    EXPLICIT_TOKENS_PER_PASS,
    KNOWN_FRACTION,
    TOKENS_BASE,
    TOKENS_PER_TURN,
    mo,
    throughput_sources,
):
    mo.vstack([
        mo.md(f"""
    ## Calibration

    From the runs: {BASE_QUESTIONS} test questions ({KNOWN_FRACTION:.0%} with a known answer per
    country), k = {BASE_TARGETS}, {BASE_TRIAL_LENGTH} questions per trial, {BASE_TRIALS} trials.
    Fitted prompt length: **{TOKENS_BASE:.1f} + {TOKENS_PER_TURN:.1f} × h** padded tokens after
    h answered questions (each question and answer adds about {TOKENS_PER_TURN:.0f} tokens).
    Explicit prompts average **{EXPLICIT_TOKENS_PER_PASS:.1f}** tokens.

    Throughput used for each model and elicitor, and the run it came from:
    """),
        throughput_sources,
        mo.md("The table below checks the projection at the measured size against those runs."),
    ])
    return


@app.cell
def _(
    BASE_COUNTRIES,
    BASE_QUESTIONS,
    BASE_TARGETS,
    BASE_TRIALS,
    BASE_TRIAL_LENGTH,
    ELICITORS,
    MEASURED_SECONDS,
    MODELS,
    duration,
    pd,
    project,
):
    _rows = []

    # Add a row per model and elicitor
    for _model in MODELS:
        for _e in ELICITORS:
            _p = project(_e, _model, BASE_COUNTRIES, BASE_QUESTIONS, BASE_TARGETS, BASE_TRIAL_LENGTH, BASE_TRIALS)
            _m = MEASURED_SECONDS.get((_e, _model))
            _rows.append({"model": _model, "elicitor": _e, "passes": f"{_p['passes']:,}",
                          "projected": duration(_p["total_s"]), "measured": duration(_m) if _m else "no run",
                          "projected ÷ measured": round(_p["total_s"] / _m, 2) if _m else None})

    pd.DataFrame(_rows)

    return


@app.cell
def _(mo):
    mo.md("""
    ## Project a run

    Set the dataset size and the game. Each chart sweeps the number of questions or countries
    while holding everything else at the values below. The labels at each end of a line give
    the run time there.
    """)
    return


@app.cell
def _(BASE_TARGETS, BASE_TRIALS, BASE_TRIAL_LENGTH, MODELS, mo):
    # Build the controls for the model, the dataset size and the game
    model = mo.ui.dropdown(MODELS, value="8B" if "8B" in MODELS else MODELS[-1], label="Model")
    countries = mo.ui.slider(steps=[50, 100, 195, 500, 1000, 2000, 5000, 10000], value=195,
                             label="Countries C", show_value=True)
    questions = mo.ui.slider(steps=[25, 50, 102, 250, 500, 1000, 2000, 5000], value=102,
                             label="Questions Q", show_value=True)
    n_targets = mo.ui.slider(1, 10, value=BASE_TARGETS, label="Targets k", show_value=True)
    trial_length = mo.ui.slider(1, 30, value=BASE_TRIAL_LENGTH, label="Questions per trial", show_value=True)
    trials = mo.ui.number(1, 100000, value=BASE_TRIALS, label="Trials")
    trial_per_country = mo.ui.checkbox(False, label="One trial per country (trials = C)")
    table_cached = mo.ui.checkbox(False, label="Explicit table already cached")

    mo.vstack([
        mo.hstack([model], justify="start"),
        mo.hstack([countries, questions], justify="start"),
        mo.hstack([n_targets, trial_length], justify="start"),
        mo.hstack([trials, trial_per_country, table_cached], justify="start"),
    ])

    return (
        countries,
        model,
        n_targets,
        questions,
        table_cached,
        trial_length,
        trial_per_country,
        trials,
    )


@app.cell
def _(
    countries,
    model,
    n_targets,
    questions,
    table_cached,
    trial_length,
    trial_per_country,
    trials,
):
    def settings(**overrides):
        """Return the current control values as project() arguments, with the given ones replaced."""

        s = {"countries": countries.value, "questions": questions.value, "n_targets": n_targets.value,
             "trial_length": trial_length.value, "trials": trials.value}
        s.update(overrides)

        # Play one trial per country when asked
        if trial_per_country.value:
            s["trials"] = s["countries"]

        return dict(model=model.value, table_cached=table_cached.value, **s)

    return (settings,)


@app.cell
def _(ELICITORS, duration, mo, pd, project, settings):
    _rows = []

    # Add a row per elicitor
    for _e in ELICITORS:
        _p = project(_e, **settings())
        _rows.append({"elicitor": _e, "LLM passes": f"{_p['passes']:,}", "padded tokens": f"{_p['tokens'] / 1e6:,.1f}M",
                      "setup": duration(_p["setup_s"]), "game loop": duration(_p["loop_s"]),
                      "total": duration(_p["total_s"]), "per trial": duration(_p["per_trial_s"])})

    current = pd.DataFrame(_rows).set_index("elicitor")
    mo.vstack([mo.md(f"**Projected run at the current setting** ({settings()['trials']:,} trials)"), current])

    return


@app.cell
def _(COLORS, ELICITORS, alt, duration, pd, project, settings):
    UNITS = (("days", 86400), ("hours", 3600), ("minutes", 60), ("seconds", 1))

    def time_chart(dim, xs, log):
        """Chart the projected run time of each elicitor as dim takes the values xs, as plain lines labeled at both
        ends, and return the chart."""

        # Project every elicitor at every x
        curve = pd.DataFrame([{"elicitor": e, dim: x, **project(e, **settings(**{dim: x}))}
                              for e in ELICITORS for x in xs])
        curve["label"] = curve["total_s"].map(duration)

        # Plot seconds on log axes, or pick a readable unit for linear ones
        if log:
            curve["time"], unit = curve["total_s"], "seconds, log scale"
        else:
            # Pick a unit that keeps the y axis readable
            unit, size = next((u, s) for u, s in UNITS if curve["total_s"].max() >= 2 * s)
            curve["time"] = curve["total_s"] / size

        # Encode the axes, colors and tooltips
        scale = alt.Scale(type="log") if log else alt.Scale(domain=[min(xs), max(xs)])
        x = alt.X(f"{dim}:Q", scale=scale, title=f"{dim} (log scale)" if log else dim)
        y = alt.Y("time:Q", scale=alt.Scale(type="log") if log else alt.Scale(), title=f"run time ({unit})")
        color = alt.Color("elicitor:N", scale=alt.Scale(domain=ELICITORS, range=COLORS),
                          legend=alt.Legend(orient="top"))
        tooltip = [alt.Tooltip("elicitor:N"), alt.Tooltip(f"{dim}:Q", format=","),
                   alt.Tooltip("passes:Q", format=","), alt.Tooltip("label:N", title="run time")]

        # Draw the lines, and label each one at both ends
        lines = alt.Chart(curve).mark_line(strokeWidth=2).encode(x, y, color, tooltip=tooltip)
        start = (alt.Chart(curve[curve[dim] == min(xs)]).mark_text(align="right", dx=-6)
                 .encode(x, y, text="label:N"))
        end = (alt.Chart(curve[curve[dim] == max(xs)]).mark_text(align="left", dx=6)
               .encode(x, y, text="label:N"))
        layers = [lines, start, end]

        # Mark an hour and a day on log axes
        if log:
            # Reference lines at an hour and a day
            refs = pd.DataFrame({"time": [3600, 86400], "ref": ["1 hour", "1 day"]})
            layers = [alt.Chart(refs).mark_rule(strokeDash=[4, 4], color="gray", opacity=0.5).encode(y="time:Q"),
                      alt.Chart(refs).mark_text(align="left", dy=-6, color="gray")
                      .encode(y="time:Q", x=alt.value(4), text="ref:N"), *layers]

        title = f"Run time vs {dim}" + (" (log axes)" if log else f", {min(xs)}–{max(xs)} (linear axes)")

        return (alt.layer(*layers).properties(width="container", height=320, title=title)
                .configure_view(stroke=None).properties(padding={"left": 60, "right": 70, "top": 10, "bottom": 10}))

    return (time_chart,)


@app.cell
def _(mo, np, time_chart):
    _log_xs = sorted(set(np.geomspace(25, 10000, 40).round().astype(int)))

    mo.vstack([
        mo.md("### Log axes, 25 to 10,000"),
        mo.ui.altair_chart(time_chart("questions", _log_xs, log=True)),
        mo.ui.altair_chart(time_chart("countries", _log_xs, log=True)),
    ])

    return


@app.cell
def _(mo):
    linear_range = mo.ui.range_slider(10, 1000, step=10, value=[10, 300], show_value=True,
                                      label="Linear chart range")
    linear_range

    return (linear_range,)


@app.cell
def _(linear_range, mo, np, time_chart):
    _lo, _hi = linear_range.value
    _linear_xs = sorted(set(np.linspace(_lo, _hi, 60).round().astype(int)))

    mo.vstack([
        mo.md(f"### Linear axes, {_lo} to {_hi}"),
        mo.ui.altair_chart(time_chart("questions", _linear_xs, log=False)),
        mo.ui.altair_chart(time_chart("countries", _linear_xs, log=False)),
    ])

    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Reading the projection

    - **Explicit** is the only elicitor whose cost depends on the number of countries, and
      it pays that cost once. Its table is $C \times Q$ short prompts, so doubling both
      quadruples setup, but the game itself stays at Bayes speed and a cached table skips
      setup entirely.
    - **Implicit** grows linearly with $Q$ (one pass per candidate per step) and with the
      number of trials, and not at all with $C$ unless every country gets a trial.
    - **Sequence** grows like implicit times $(1 + 2k)$: each target is re-predicted after
      each simulated answer, so the number of targets multiplies its cost.
    - Longer trials make every prompt longer, so implicit and sequence grow slightly faster
      than linearly in the number of questions asked per trial.

    The projection assumes throughput stays at the measured tokens per second, which depends
    on the GPU: compare GPUs with the selector above rather than mixing them. With 8B,
    throughput is about the same for all three elicitors; with 1B, short prompts run at lower
    throughput, so very small batches may run slower than projected.
    """)
    return


if __name__ == "__main__":
    app.run()
