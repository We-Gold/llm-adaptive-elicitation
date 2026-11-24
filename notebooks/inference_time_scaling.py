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
    then turns tokens into seconds with the throughput measured on an L40S.

    | elicitor | LLM passes | grows with |
    |---|---|---|
    | **explicit** | $C \times Q$, once, to fill the country × question table; then exact Bayes with no LLM calls | countries × questions |
    | **implicit** | $n$ per question asked, one per remaining candidate | questions × trials |
    | **sequence** | $k + n(1 + 2k)$ per question asked: each target now, each candidate, and each target after each simulated answer | questions × targets × trials |

    $C$ is the number of countries, $Q$ the number of questions, $k$ the number of target
    questions per trial and $n$ the number of candidate questions left. Implicit and
    sequence also predict the $k$ targets before every question, for each of the 3 play
    methods (random, model IG, oracle IG).

    A prompt's length grows with the history: about $a + b\,h$ padded tokens after $h$
    answered questions. $a$ and $b$ are fitted to the measured token totals below.
    """)
    return


@app.cell
def _():
    # Measured baseline: 102 test questions, 195 countries, k = 5, 10 questions per trial, 100 trials,
    # batches of 64 on an L40S. Totals are padded tokens over a whole run.
    BASE_COUNTRIES = 195
    BASE_QUESTIONS = 102
    BASE_TARGETS = 5
    BASE_TRIAL_LENGTH = 10
    BASE_TRIALS = 100
    KNOWN_FRACTION = 0.99  # share of questions with a known answer for a country (~101 of 102)
    PLAY_METHODS = 3  # random, model IG, oracle IG: each records target predictions

    MEASURED_TOKENS = {"explicit": 0.51e6, "implicit": 10.55e6, "sequence": 115.2e6}
    EXPLICIT_PASSES = BASE_COUNTRIES * BASE_QUESTIONS

    # Padded tokens per second, from each run's token total and measured time
    THROUGHPUT = {
        "1B": {"explicit": 27e3, "implicit": 50e3, "sequence": 58e3},
        "8B": {"explicit": 9.2e3, "implicit": 10.3e3, "sequence": 9.8e3},
    }
    MODEL_LOAD_S = {"1B": 4.0, "8B": 8.0}
    BAYES_S_PER_TRIAL = 0.03  # explicit's game loop at the baseline size, for all 3 methods

    # Measured game-loop seconds, to check the projection against
    MEASURED_SECONDS = {
        ("explicit", "1B"): 26, ("explicit", "8B"): 66,
        ("implicit", "1B"): 224, ("implicit", "8B"): 987,
        ("sequence", "1B"): 1978, ("sequence", "8B"): 11760,
    }
    ELICITORS = ["explicit", "implicit", "sequence"]
    COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # fixed categorical order: blue, orange, aqua
    return (
        BASE_COUNTRIES,
        BASE_QUESTIONS,
        BASE_TARGETS,
        BASE_TRIALS,
        BASE_TRIAL_LENGTH,
        BAYES_S_PER_TRIAL,
        COLORS,
        ELICITORS,
        EXPLICIT_PASSES,
        KNOWN_FRACTION,
        MEASURED_SECONDS,
        MEASURED_TOKENS,
        MODEL_LOAD_S,
        PLAY_METHODS,
        THROUGHPUT,
    )


@app.cell
def _(PLAY_METHODS):
    def trial_counts(elicitor, n_candidates, n_targets, trial_length):
        """Passes in one trial, and the sum of history lengths over those passes.

        Padded tokens are then a * passes + b * history_sum.
        """
        passes = history_sum = 0
        steps = min(trial_length, n_candidates)
        # Target predictions before each question and after the last one, for every play method
        for h in range(steps + 1):
            passes += PLAY_METHODS * n_targets
            history_sum += PLAY_METHODS * n_targets * h
        # Scoring the candidates before each question
        for h in range(steps):
            n = n_candidates - h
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
    np,
    trial_counts,
):
    # Fit tokens-per-pass a + b*h to the implicit and sequence token totals
    _n = round(BASE_QUESTIONS * KNOWN_FRACTION) - BASE_TARGETS
    _rows = [trial_counts(e, _n, BASE_TARGETS, BASE_TRIAL_LENGTH) for e in ("implicit", "sequence")]
    _y = [MEASURED_TOKENS["implicit"] / BASE_TRIALS, MEASURED_TOKENS["sequence"] / BASE_TRIALS]
    TOKENS_BASE, TOKENS_PER_TURN = np.linalg.solve(np.array(_rows, float), _y)
    # Explicit prompts hold one country and one question, with no history
    EXPLICIT_TOKENS_PER_PASS = MEASURED_TOKENS["explicit"] / EXPLICIT_PASSES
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
        """Projected passes, padded tokens and seconds for one play run."""
        n_candidates = max(round(questions * KNOWN_FRACTION) - n_targets, 0)
        load = MODEL_LOAD_S[model]
        if elicitor == "explicit":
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
        """Seconds as a short human-readable duration."""
        for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
            if seconds >= size:
                return f"{seconds / size:.1f} {unit}"
        return f"{seconds:.1f} s"

    return duration, project


@app.cell
def _(EXPLICIT_TOKENS_PER_PASS, TOKENS_BASE, TOKENS_PER_TURN, mo):
    mo.md(f"""
    ## Calibration

    Fitted prompt length: **{TOKENS_BASE:.1f} + {TOKENS_PER_TURN:.1f} × h** padded tokens after
    h answered questions (each question and answer adds about {TOKENS_PER_TURN:.0f} tokens).
    Explicit prompts average **{EXPLICIT_TOKENS_PER_PASS:.1f}** tokens.
    The table checks the projection at the baseline size against the measured runs.
    """)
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
    duration,
    pd,
    project,
):
    _rows = []
    for _model in ("1B", "8B"):
        for _e in ELICITORS:
            _p = project(_e, _model, BASE_COUNTRIES, BASE_QUESTIONS, BASE_TARGETS, BASE_TRIAL_LENGTH, BASE_TRIALS)
            _m = MEASURED_SECONDS[(_e, _model)]
            _rows.append({"model": _model, "elicitor": _e, "passes": f"{_p['passes']:,}",
                          "projected": duration(_p["total_s"]), "measured": duration(_m),
                          "projected ÷ measured": round(_p["total_s"] / _m, 2)})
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
def _(BASE_TARGETS, BASE_TRIALS, BASE_TRIAL_LENGTH, mo):
    model = mo.ui.dropdown(["1B", "8B"], value="8B", label="Model")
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
        """The current control values, with some replaced."""
        s = {"countries": countries.value, "questions": questions.value, "n_targets": n_targets.value,
             "trial_length": trial_length.value, "trials": trials.value}
        s.update(overrides)
        if trial_per_country.value:
            s["trials"] = s["countries"]
        return dict(model=model.value, table_cached=table_cached.value, **s)

    return (settings,)


@app.cell
def _(ELICITORS, duration, mo, pd, project, settings):
    _rows = []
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
        """Projected run time for each elicitor as dim takes the values xs, as plain lines labeled at both ends."""
        curve = pd.DataFrame([{"elicitor": e, dim: x, **project(e, **settings(**{dim: x}))}
                              for e in ELICITORS for x in xs])
        curve["label"] = curve["total_s"].map(duration)
        if log:
            curve["time"], unit = curve["total_s"], "seconds, log scale"
        else:
            # Pick a unit that keeps the y axis readable
            unit, size = next((u, s) for u, s in UNITS if curve["total_s"].max() >= 2 * s)
            curve["time"] = curve["total_s"] / size

        scale = alt.Scale(type="log") if log else alt.Scale(domain=[min(xs), max(xs)])
        x = alt.X(f"{dim}:Q", scale=scale, title=f"{dim} (log scale)" if log else dim)
        y = alt.Y("time:Q", scale=alt.Scale(type="log") if log else alt.Scale(), title=f"run time ({unit})")
        color = alt.Color("elicitor:N", scale=alt.Scale(domain=ELICITORS, range=COLORS),
                          legend=alt.Legend(orient="top"))
        tooltip = [alt.Tooltip("elicitor:N"), alt.Tooltip(f"{dim}:Q", format=","),
                   alt.Tooltip("passes:Q", format=","), alt.Tooltip("label:N", title="run time")]
        lines = alt.Chart(curve).mark_line(strokeWidth=2).encode(x, y, color, tooltip=tooltip)
        start = (alt.Chart(curve[curve[dim] == min(xs)]).mark_text(align="right", dx=-6)
                 .encode(x, y, text="label:N"))
        end = (alt.Chart(curve[curve[dim] == max(xs)]).mark_text(align="left", dx=6)
               .encode(x, y, text="label:N"))
        layers = [lines, start, end]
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

    The projection assumes throughput stays at the measured tokens per second. With 8B
    that held across all three elicitors; with 1B short prompts run at lower throughput,
    so very small batches may run slower than projected.
    """)
    return


if __name__ == "__main__":
    app.run()
