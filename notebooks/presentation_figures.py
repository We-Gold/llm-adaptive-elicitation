import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import yaml

    # Every number comes from experiments/results.py, as in results/<experiment>/ (make report)
    from experiments import results

    return alt, json, mo, np, pd, results, yaml


@app.cell
def _(mo):
    # Run sets: model size -> experiment folder under outputs/
    RUN_SETS = {
        "Original": {"1B": "compare", "8B": "compare_8b"},
        "Tuned": {"1B": "compare_tuned_1b", "8B": "compare_tuned_8b"},
    }
    run_set = mo.ui.radio(options=list(RUN_SETS), value="Tuned", inline=True, label="Results")
    return RUN_SETS, run_set


@app.cell
def _(mo, run_set):
    mo.vstack([
        mo.md(r"""
    # Presentation figures

    Slide-ready plots and tables built from the runs under `outputs/`, grouped by experiment. The
    toggle switches every figure between the original and the tuned runs; the before/after table under
    *Training setup* compares them directly. Each chart's `...` menu saves it as PNG or SVG.
    """),
        run_set,
    ])
    return


@app.cell
def _(RUN_SETS, mo, run_set):
    ROOT = mo.notebook_dir().parent
    OUT = ROOT / "outputs"

    EXPERIMENTS = RUN_SETS[run_set.value]
    SIZE_LABEL = {"1B": "Llama-3.2-1B", "8B": "Llama-3.1-8B"}
    TABLE_SIZE = "8B"  # size shown in the compact step-by-step tables
    BASE_ENTITIES = 195  # countries in the dataset, the entity count every run was measured at
    TUNE = "tune"

    # The "sequence" model is the approach of Wang et al. (2025)
    MODELS = {"explicit": "Explicit", "implicit": "Implicit", "sequence": "Wang et al."}
    return BASE_ENTITIES, EXPERIMENTS, MODELS, OUT, ROOT, SIZE_LABEL, TABLE_SIZE, TUNE


@app.cell
def _(EXPERIMENTS, MODELS, OUT, json, mo):
    def finished(run):
        """True when a run folder exists and its run_info says it finished."""
        info = run / "run_info.json"
        return info.exists() and json.loads(info.read_text()).get("status") == "done"

    _steps = [f"{kind}_{key}" for kind in ("context", "play") for key in MODELS] + ["play_oracle"]
    _missing = [f"{exp}/{step}" for exp in EXPERIMENTS.values() for step in _steps if not finished(OUT / exp / step)]
    mo.callout(mo.md("Not finished yet, left out of the figures: " + ", ".join(f"`{m}`" for m in _missing)),
               kind="warn") if _missing else None
    return (finished,)


@app.cell
def _(alt):
    # Categorical slots 1-3 of the validated reference palette, plus neutral references
    SERIES = ["Explicit", "Implicit", "Wang et al.", "Random", "Oracle"]
    COLORS = ["#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919"]
    DASHES = [[1, 0], [1, 0], [1, 0], [6, 4], [2, 3]]
    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

    color_scale = alt.Scale(domain=SERIES, range=COLORS)

    # "Save as PNG" in each chart's menu renders at 4x the on-screen size (SVG is vector already)
    alt.renderers.set_embed_options(scaleFactor=4)

    def series_enc(present, legend=True):
        """Color and dash channels keyed to the series in this chart, so the legend lists only those."""
        keep = [s for s in SERIES if s in set(present)]
        leg = alt.Legend(title=None, symbolType="stroke", symbolOpacity=1) if legend else None
        color = alt.Color("series:N", scale=alt.Scale(domain=keep, range=[COLORS[SERIES.index(s)] for s in keep]),
                          legend=leg)
        dash = alt.StrokeDash("series:N", scale=alt.Scale(domain=keep, range=[DASHES[SERIES.index(s)] for s in keep]),
                              legend=leg)
        return color, dash

    @alt.theme.register("slides", enable=True)
    def _slides():
        font = "Helvetica Neue, Helvetica, Arial, sans-serif"
        return alt.theme.ThemeConfig(
            config={
                "background": "#ffffff",
                "font": font,
                "view": {"stroke": None, "continuousWidth": 380, "continuousHeight": 280},
                "axis": {
                    "labelFontSize": 15,
                    "titleFontSize": 17,
                    "titleFontWeight": "normal",
                    "labelColor": MUTED,
                    "titleColor": TEXT,
                    "gridColor": GRID,
                    "domainColor": "#bdbdbd",
                    "tickColor": "#bdbdbd",
                    "titlePadding": 10,
                },
                "header": {"labelFontSize": 17, "labelColor": TEXT, "title": None},
                "legend": {
                    "labelFontSize": 16,
                    "labelColor": TEXT,
                    "orient": "top",
                    "symbolStrokeWidth": 3,
                    "symbolSize": 300,
                    "columnPadding": 24,
                },
                "line": {"strokeWidth": 3},
                "point": {"size": 70, "filled": True},
                "text": {"fontSize": 15, "color": TEXT},
            }
        )

    MODEL_SERIES = SERIES[:3]
    return MODEL_SERIES, MUTED, SERIES, TEXT, color_scale, series_enc


@app.cell
def _(MODEL_SERIES, MUTED, SERIES, TEXT, alt, pd):
    def chart_table(df, muted_rows=(), rules_after=(), bold=(), font=17, row_h=38, pad=14):
        """Draw a DataFrame of strings as a booktabs-style Altair table (exports like any chart).

        muted_rows: row indices drawn in grey (reference rows); rules_after: row indices followed by a
        thin rule; bold: (row index, column name) cells to emphasize.
        """
        cols = list(df.columns)
        widths = [0.58 * font * max(len(str(v)) for v in [c, *df[c]]) + 2 * pad for c in cols]
        widths = [max(w, 3.2 * font) for w in widths]
        lefts = [sum(widths[:j]) for j in range(len(cols))]
        total_w, total_h = sum(widths), row_h * (len(df) + 1)

        cells = []
        for j, c in enumerate(cols):
            left = j == 0
            x = lefts[j] + pad if left else lefts[j] + widths[j] - pad
            cells.append({"x": x, "y": row_h / 2, "text": str(c), "left": left, "bold": True, "ink": TEXT})
            for i, v in enumerate(df[c]):
                cells.append({"x": x, "y": row_h * (i + 1.5), "text": str(v), "left": left,
                              "bold": (i, c) in bold, "ink": MUTED if i in muted_rows else TEXT})
        cells = pd.DataFrame(cells)

        def _text(left, is_bold):
            sub = cells[(cells.left == left) & (cells.bold == is_bold)]
            return alt.Chart(sub).mark_text(
                align="left" if left else "right", baseline="middle", fontSize=font,
                fontWeight="bold" if is_bold else "normal",
            ).encode(alt.X("x:Q", scale=None), alt.Y("y:Q", scale=None), alt.Color("ink:N", scale=None), text="text:N")

        heavy = [0, row_h, total_h]  # top, below header, bottom
        light = [row_h * (i + 2) for i in rules_after]
        rules = pd.DataFrame([{"y": y, "w": 2 if y in heavy else 1} for y in heavy + light])
        rule = alt.Chart(rules).mark_rule(color=TEXT).encode(
            alt.Y("y:Q", scale=None), alt.X(datum=0, scale=None), alt.X2(datum=total_w),
            alt.StrokeWidth("w:Q", scale=None), alt.Opacity(value=1),
        )
        layers = [_text(left, b) for left in (True, False) for b in (True, False)]
        return alt.layer(rule, *layers).properties(width=total_w, height=total_h).configure_view(stroke=None)

    def steps_table(long, step_col, value_col, steps, corner, fmt, best="max"):
        """Compact table: one row per series, one column per step; best model per column in bold."""
        sub = long[long[step_col].isin(steps)]
        wide = sub.pivot(index="series", columns=step_col, values=value_col)
        wide = wide.loc[[s for s in SERIES if s in wide.index], steps]
        bold = set()
        for k in steps:
            # bold every model tied with the best on the displayed value; nothing if all models tie
            shown = wide.loc[[s for s in MODEL_SERIES if s in wide.index], k].map(fmt)
            target = fmt(wide.loc[shown.index, k].max() if best == "max" else wide.loc[shown.index, k].min())
            winners = shown.index[shown == target]
            if len(winners) < len(shown):
                bold.update((list(wide.index).index(w), str(k)) for w in winners)
        out = pd.DataFrame({corner: wide.index})
        for k in steps:
            out[str(k)] = [fmt(v) for v in wide[k]]
        refs = [i for i, s in enumerate(wide.index) if s not in MODEL_SERIES]
        rules = (min(refs) - 1,) if refs else ()
        return chart_table(out, muted_rows=refs, rules_after=rules, bold=bold)

    return chart_table, steps_table


@app.cell
def _(EXPERIMENTS, MODELS, OUT, SIZE_LABEL, finished, pd, results):
    # Experiment 1 data: per (size, model, answered questions), from the context runs' per-trial results
    def _summarize_context():
        rows, seen_random = [], set()
        for size, exp in EXPERIMENTS.items():
            for key, label in MODELS.items():
                if not finished(OUT / exp / f"context_{key}"):
                    continue
                per_length, _ = results.context_summary(results.Run.load(OUT / exp / f"context_{key}"))
                common = {"size_key": size, "size": SIZE_LABEL[size]}
                rows.append(per_length.assign(**common, series=label).rename(columns={
                    "ig_ratio_lo": "lo", "ig_ratio_hi": "hi", "spearman_lo": "sp_lo", "spearman_hi": "sp_hi"}))
                if size not in seen_random:  # random choice is model-independent
                    seen_random.add(size)
                    rows.append(per_length[["n_context", "random_ratio"]].rename(columns={"random_ratio": "ig_ratio"})
                                .assign(**common, series="Random", spearman=0.0))
        return pd.concat(rows, ignore_index=True)

    context = _summarize_context()
    return (context,)


@app.cell
def _(EXPERIMENTS, MODELS, OUT, SIZE_LABEL, finished, pd, results):
    # Experiment 2 data: per (size, model, questions asked), each model choosing its own questions. Means over
    # the games, with 95% percentile-bootstrap intervals from resampling the games.
    def _load_play():
        sources = []  # (size, series, run folder, method)
        for size, exp in EXPERIMENTS.items():
            sources += [(size, label, OUT / exp / f"play_{key}", "model_ig") for key, label in MODELS.items()]
            sources += [(size, "Random", OUT / exp / "play_oracle", "random"),
                        (size, "Oracle", OUT / exp / "play_oracle", "model_ig")]
        rows = []
        for size, series, run, method in sources:
            if not finished(run):
                continue
            summary = results.play_summary(results.Run.load(run))
            rows.append(summary[summary.method == method].assign(size_key=size, size=SIZE_LABEL[size], series=series)
                        .rename(columns={"n_consistent_lo": "lo", "n_consistent_hi": "hi", "identified_lo": "id_lo",
                                         "identified_hi": "id_hi", "n_trials": "n_games"}))
        return pd.concat(rows, ignore_index=True)

    play = _load_play()
    return (play,)


@app.cell
def _(EXPERIMENTS, MODELS, OUT, SIZE_LABEL, finished, pd, results):
    # Cost data: seconds per game with the model choosing its own questions. Model loading is left out for
    # every model; explicit's one-time country x question table is spread over the games played.
    def _own_cost(exp, key):
        costs = results.play_costs(results.Run.load(OUT / exp / f"play_{key}"))
        return costs[costs.method == "model_ig"].iloc[0]

    def _load_costs():
        rows = []
        for size, exp in EXPERIMENTS.items():
            # implicit's setup is only the model load
            load_s = _own_cost(exp, "implicit").setup_s if finished(OUT / exp / "play_implicit") else 0.0
            for key, label in MODELS.items():
                if not finished(OUT / exp / f"play_{key}"):
                    continue
                own = _own_cost(exp, key)
                n_trials = own.n_trials
                # explicit only: its table's time includes the model load
                fill_s = max(own.table_s - load_s, 0.0) if pd.notna(own.table_s) else 0.0
                rows.append({"size_key": size, "size": SIZE_LABEL[size], "series": label, "n_trials": n_trials,
                             "game_s": own.s_per_game, "fill_s": fill_s, "select_s": own.select_s_per_game,
                             "target_s": own.target_s_per_game, "table_s": fill_s / n_trials,
                             "seconds": own.s_per_game + fill_s / n_trials})
        return pd.DataFrame(rows)

    costs = _load_costs()
    return (costs,)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Baseline: reproducing Wang et al.

    **Shows:** our run of Wang et al.'s code matches the paper's target accuracy, so the comparison
    below uses a faithful baseline.
    """)
    return


@app.cell
def _(ROOT, chart_table, pd):
    _fig2 = pd.read_csv(ROOT / "reproduce" / "replication" / "fig2.csv")
    _names = {"ours": "Wang et al. (meta-trained)", "ict": "In-context tuning", "base": "Llama-3.1-8B (base)"}
    _at4 = _fig2[_fig2.n_selected == 4].set_index("model").loc[list(_names)]
    _tbl = pd.DataFrame({
        "Model": [_names[m] for m in _at4.index],
        "Reported": [f"{v:.1%}" for v in _at4.paper_accuracy],
        "Reproduced": [f"{a:.1%} ± {s * 100:.1f}" for a, s in zip(_at4.accuracy, _at4.acc_sd_seeds)],
    })
    table_reproduction = chart_table(_tbl)
    table_reproduction
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Training setup

    **Shows:** how the three models were trained, and that label smoothing fixes the explicit
    model's overconfident predictions (val IG ratio 0.64 → 0.81 at lr 1e-4, 1B). The before/after
    table shows what the tuned settings changed on test.
    """)
    return


@app.cell
def _(MODELS, OUT, RUN_SETS, SIZE_LABEL, chart_table, finished, pd, results):
    # Original -> tuned on test: mean IG ratio and Spearman over 0-10 answered questions (the range tuning
    # selected on), and identified after 10 questions in play
    def _summary(exp, key):
        out = {}
        if finished(OUT / exp / f"context_{key}"):
            _, overall = results.context_summary(results.Run.load(OUT / exp / f"context_{key}"))
            out["ig"], out["sp"] = overall["ig_ratio"], overall["spearman"]
        if finished(OUT / exp / f"play_{key}"):
            m = results.play_summary(results.Run.load(OUT / exp / f"play_{key}"))
            out["id"] = m[(m.method == "model_ig") & (m.n_selected == m.n_selected.max())].identified.iloc[0]
        return out

    def _arrow(a, b, fmt):
        return f"{fmt(a) if a is not None else '–'} → {fmt(b) if b is not None else '–'}"

    _rows = []
    for _size in SIZE_LABEL:
        for _key, _label in MODELS.items():
            _o = _summary(RUN_SETS["Original"][_size], _key)
            _t = _summary(RUN_SETS["Tuned"][_size], _key)
            _rows.append({
                "Original → tuned": f"{_label} ({_size})",
                "IG ratio": _arrow(_o.get("ig"), _t.get("ig"), lambda v: f"{v:.2f}"),
                "Spearman ρ": _arrow(_o.get("sp"), _t.get("sp"), lambda v: f"{v:.2f}"),
                "Identified": _arrow(_o.get("id"), _t.get("id"), lambda v: f"{v:.0%}"),
            })
    table_tuning = chart_table(pd.DataFrame(_rows), rules_after=(len(MODELS) - 1,))
    table_tuning
    return


@app.cell
def _(EXPERIMENTS, MODELS, OUT, chart_table, pd, yaml):
    def _settings(cfg):
        lora, optim, task = cfg["backbone"]["lora"], cfg["optim"], cfg["task"]
        return {
            "Learning rate": f"{optim['lr']:.0e}".replace("e-0", "e-"),
            "Label smoothing": f"{task.get('label_smoothing', 0):g}",  # absent in runs that predate the option
            "Max history length": str(task.get("history", {}).get("max_len", "–")),
            "Steps": str(optim["max_steps"]),
            "Batch size": str(optim["batch_size"] * optim["grad_accum"]),
            "Warmup steps": str(optim["warmup_steps"]),
            "Weight decay": f"{optim['weight_decay']:g}",
            "LoRA r / α / dropout": f"{lora['r']} / {lora['lora_alpha']} / {lora['lora_dropout']:g}",
            "LoRA modules": ", ".join(lora["target_modules"]),
        }

    def _hparam_table():
        cols = {}
        for key, label in MODELS.items():
            per_size = [_settings(yaml.safe_load((OUT / exp / f"train_{key}" / "config.yaml").read_text()))
                        for exp in EXPERIMENTS.values()]
            # show "1B / 8B" only where the sizes differ
            cols[label] = {k: " / ".join(dict.fromkeys(s[k] for s in per_size)) for k in per_size[0]}
        return pd.DataFrame(cols).rename_axis("").reset_index()

    table_hparams = chart_table(_hparam_table())
    table_hparams
    return


@app.cell
def _(TUNE, alt, pd, results):
    # The tune experiment's explicit models without posterior smoothing (eps 0), by their training settings
    _rows = []
    for _run in results.find_runs(TUNE):
        if _run.kind == "context" and _run.model == "explicit" and _run.settings.get("elicitor.eps") == 0:
            _settings = _run.settings
            _rows.append({"lr": _settings["optim.lr"], "label_smoothing": _settings["task.label_smoothing"],
                          "ig_ratio": results.context_summary(_run)[1]["ig_ratio"],
                          "best_val_loss": _run.model_run.info.get("best_val_loss")})
    _explicit = pd.DataFrame(_rows)
    _explicit["lr_label"] = _explicit.lr.map(lambda v: f"{v:.0e}".replace("e-0", "e-"))
    _lr_order = [f"{v:.0e}".replace("e-0", "e-") for v in sorted(_explicit.lr.unique())]

    _base = alt.Chart(_explicit).encode(
        alt.X("label_smoothing:O", title="Label smoothing", axis=alt.Axis(labelAngle=0)),
        alt.Y("lr_label:O", title="Learning rate", sort=_lr_order),
    )
    _cells = _base.mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=4).encode(
        alt.Color("ig_ratio:Q", title="Val IG ratio", scale=alt.Scale(scheme="blues", domain=[0.5, 0.85]),
                  legend=alt.Legend(orient="right", gradientLength=200)),
        tooltip=[alt.Tooltip("lr_label:N", title="lr"), alt.Tooltip("label_smoothing:Q", title="Smoothing"),
                 alt.Tooltip("ig_ratio:Q", title="Val IG ratio", format=".3f"),
                 alt.Tooltip("best_val_loss:Q", title="Best val loss", format=".3f")],
    )
    _labels = _base.mark_text(fontSize=18).encode(
        text=alt.Text("ig_ratio:Q", format=".2f"),
        color=alt.condition("datum.ig_ratio > 0.72", alt.value("#ffffff"), alt.value("#191919")),
    )

    fig_smoothing = (_cells + _labels).properties(width=330, height=250)
    fig_smoothing
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Experiment 1: question quality given a fixed history

    **Question:** given the same answered questions, how good is the next question each model picks?
    Every model sees the same random histories of 0–15 answered questions and is scored against exact
    information gain.

    **Shows:** Explicit and Implicit pick near-best opening questions and rank candidates well;
    Wang et al. stays near random. All models get worse as the history grows.
    """)
    return


@app.cell
def _(SIZE_LABEL, alt, context, series_enc):
    _x = alt.X("n_context:Q", title="Answered questions", axis=alt.Axis(values=[0, 3, 6, 9, 12, 15]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_context:Q", title="Answered"),
            alt.Tooltip("ig_ratio:Q", title="IG ratio", format=".3f"),
            alt.Tooltip("lo:Q", title="95% CI low", format=".3f"),
            alt.Tooltip("hi:Q", title="95% CI high", format=".3f")]

    _color, _dash = series_enc(context.series)
    _plain, _ = series_enc(context.series, legend=False)
    _band = alt.Chart().mark_area(opacity=0.15).encode(
        _x, alt.Y("lo:Q"), alt.Y2("hi:Q"), color=_color
    ).transform_filter("datum.series != 'Random'")
    _line = alt.Chart().mark_line().encode(
        _x, alt.Y("ig_ratio:Q", title="IG ratio (chosen / best)", scale=alt.Scale(domain=[0, 1])),
        color=_color, strokeDash=_dash,
    )
    _pts = alt.Chart().mark_point().encode(_x, alt.Y("ig_ratio:Q"), color=_plain, tooltip=_tip).transform_filter(
        "datum.series != 'Random'"
    )

    fig_ig_ratio = alt.layer(_band, _line, _pts, data=context).facet(
        column=alt.Column("size:N", sort=list(SIZE_LABEL.values()))
    )
    fig_ig_ratio
    return


@app.cell
def _(TABLE_SIZE, context, steps_table):
    table_ig_ratio = steps_table(
        context[context.size_key == TABLE_SIZE], "n_context", "ig_ratio", [0, 3, 6, 10, 15],
        corner="Answered questions", fmt=lambda v: f"{v:.2f}",
    )
    table_ig_ratio
    return


@app.cell
def _(MUTED, SIZE_LABEL, alt, context, series_enc):
    _models = context[context.series != "Random"]
    _color, _dash = series_enc(_models.series)
    _plain, _ = series_enc(_models.series, legend=False)
    _x = alt.X("n_context:Q", title="Answered questions", axis=alt.Axis(values=[0, 3, 6, 9, 12, 15]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_context:Q", title="Answered"),
            alt.Tooltip("spearman:Q", title="Spearman", format=".3f")]

    _zero = alt.Chart().mark_rule(color=MUTED, strokeDash=[6, 4], strokeWidth=1.5).encode(y=alt.datum(0))
    _band = alt.Chart().mark_area(opacity=0.15).encode(_x, alt.Y("sp_lo:Q"), alt.Y2("sp_hi:Q"), color=_color)
    _line = alt.Chart().mark_line().encode(
        _x, alt.Y("spearman:Q", title="Spearman ρ with exact IG", scale=alt.Scale(domain=[-0.2, 1])),
        color=_color, strokeDash=_dash,
    )
    _pts = alt.Chart().mark_point().encode(_x, alt.Y("spearman:Q"), color=_plain, tooltip=_tip)

    fig_spearman = alt.layer(_zero, _band, _line, _pts, data=_models).facet(
        column=alt.Column("size:N", sort=list(SIZE_LABEL.values()))
    )
    fig_spearman
    return


@app.cell
def _(TABLE_SIZE, context, steps_table):
    _models = context[(context.size_key == TABLE_SIZE) & (context.series != "Random")]
    table_spearman = steps_table(
        _models, "n_context", "spearman", [0, 3, 6, 10, 15], corner="Answered questions",
        fmt=lambda v: f"{v:.2f}",
    )
    table_spearman
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Experiment 2: playing full games

    **Question:** when each model picks all 10 questions itself, how quickly does it narrow down the
    hidden country, and at what cost?

    **Shows:** Explicit and Implicit cut the candidates far faster than Wang et al., which is no
    better than random, and they are 10–100× cheaper per game. Explicit is cheapest with 195 countries,
    but its table grows with the number of entities while Implicit's cost does not, so Implicit wins
    beyond a few thousand entities.
    """)
    return


@app.cell
def _(SIZE_LABEL, alt, play, series_enc):
    _x = alt.X("n_selected:Q", title="Questions asked", axis=alt.Axis(values=[0, 2, 4, 6, 8, 10]))
    _y = alt.Y("n_consistent:Q", title="Countries remaining", scale=alt.Scale(type="log", domain=[1, 200]),
               axis=alt.Axis(values=[1, 3, 10, 30, 100]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_selected:Q", title="Asked"),
            alt.Tooltip("n_consistent:Q", title="Countries left", format=".1f"),
            alt.Tooltip("lo:Q", title="95% CI low", format=".1f"),
            alt.Tooltip("hi:Q", title="95% CI high", format=".1f"),
            alt.Tooltip("identified:Q", title="Identified", format=".0%")]

    _color, _dash = series_enc(play.series)
    _plain, _ = series_enc(play.series, legend=False)
    _band = alt.Chart().mark_area(opacity=0.15).encode(_x, alt.Y("lo:Q"), alt.Y2("hi:Q"), color=_color)
    _line = alt.Chart().mark_line().encode(_x, _y, color=_color, strokeDash=_dash)
    _pts = alt.Chart().mark_point().encode(_x, _y, color=_plain, tooltip=_tip).transform_filter(
        "datum.series != 'Random' && datum.series != 'Oracle'"
    )

    fig_play = alt.layer(_band, _line, _pts, data=play).facet(column=alt.Column("size:N", sort=list(SIZE_LABEL.values())))
    fig_play
    return


@app.cell
def _(TABLE_SIZE, play, steps_table):
    table_play_steps = steps_table(
        play[play.size_key == TABLE_SIZE], "n_selected", "n_consistent", [0, 2, 4, 6, 8, 10],
        corner="Questions asked", fmt=lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}", best="min",
    )
    table_play_steps
    return


@app.cell
def _(SIZE_LABEL, chart_table, pd, play):
    _last = play[play.n_selected == play.n_selected.max()]
    _rows, _rules = [], []
    for _size in SIZE_LABEL.values():
        for _series in ["Explicit", "Implicit", "Wang et al."]:
            _r = _last[(_last["size"] == _size) & (_last.series == _series)]
            if len(_r):
                _rows.append((f"{_series} ({_size.split('-')[-1]})", _r.iloc[0]))
        _rules.append(len(_rows) - 1)
    for _series in ["Random", "Oracle"]:  # model-independent: identical at both sizes, so show the first found
        _r = _last[_last.series == _series]
        if len(_r):
            _rows.append((_series, _r.iloc[0]))

    _tbl = pd.DataFrame({
        "After 10 questions": [n for n, _ in _rows],
        "Identified": [f"{r.identified * 100:.0f}% [{r.id_lo * 100:.0f}, {r.id_hi * 100:.0f}]" for _, r in _rows],
        "Countries left": [f"{r.n_consistent:.1f} [{r.lo:.1f}, {r.hi:.1f}]" for _, r in _rows],
    })
    _refs = [i for i, (n, _) in enumerate(_rows) if n in ("Random", "Oracle")]
    table_play = chart_table(_tbl, muted_rows=_refs, rules_after=tuple(_rules))
    table_play
    return


@app.cell
def _(SERIES, SIZE_LABEL, alt, color_scale, costs):
    _x = alt.X("series:N", title=None, sort=SERIES[:3], axis=alt.Axis(labelAngle=0, labelFontSize=16))
    _y = alt.Y("seconds:Q", title="Seconds per game (log)", scale=alt.Scale(type="log", domain=[0.01, 100]),
               axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100], format="~g"))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("seconds:Q", title="Total s/game", format=".3f"),
            alt.Tooltip("select_s:Q", title="Choosing questions", format=".3f"),
            alt.Tooltip("target_s:Q", title="Predicting targets", format=".3f"),
            alt.Tooltip("table_s:Q", title="Table (amortized)", format=".3f")]

    _bars = alt.Chart().mark_bar(size=56, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        _x, _y, alt.Y2(datum=0.01), color=alt.Color("series:N", scale=color_scale, legend=None), tooltip=_tip
    )
    _text = alt.Chart().mark_text(dy=-12).encode(
        _x, _y, text=alt.Text("label:N")
    ).transform_calculate(label="datum.seconds < 1 ? format(datum.seconds, '.2f') + ' s' : format(datum.seconds, '.1f') + ' s'")

    fig_cost = alt.layer(_bars, _text, data=costs).properties(width=300, height=280).facet(
        column=alt.Column("size:N", sort=list(SIZE_LABEL.values()))
    )
    fig_cost
    return


@app.cell
def _(BASE_ENTITIES, SIZE_LABEL, alt, costs, np, pd, series_enc):
    # Projected seconds per game as the entity set grows, at the measured number of games (100) and questions.
    # Explicit: its table (entities x questions passes) and its exact-Bayes loop both scale with the entities.
    # Implicit: its prompts never list the entities, so its measured cost per game stays fixed.
    _entities = np.unique(np.round(np.logspace(np.log10(50), 5, 60)).astype(int))
    _rows = []
    for _, _c in costs[costs.series.isin(["Explicit", "Implicit"])].iterrows():
        _scale = _entities / BASE_ENTITIES
        _sec = (_c.fill_s / _c.n_trials + _c.game_s) * _scale if _c.series == "Explicit" else np.full(len(_scale), _c.game_s)
        _rows.append(pd.DataFrame({"size": _c["size"], "series": _c.series, "entities": _entities, "seconds": _sec}))
    _proj = pd.concat(_rows, ignore_index=True)

    # Where explicit's line crosses implicit's, per size
    _cross = []
    for _size, _g in costs.groupby("size"):
        if not {"Explicit", "Implicit"} <= set(_g.series):
            continue
        _e, _i = _g[_g.series == "Explicit"].iloc[0], _g[_g.series == "Implicit"].iloc[0]
        _per_entity = (_e.fill_s / _e.n_trials + _e.game_s) / BASE_ENTITIES
        _n = _i.game_s / _per_entity
        _cross.append({"size": _size, "entities": _n, "seconds": _i.game_s, "label": f"≈{_n / 1000:.1f}k"})
    _cross = pd.DataFrame(_cross).assign(kind="cross")
    _measured = costs[costs.series.isin(["Explicit", "Implicit"])][["size", "series", "seconds"]].assign(
        entities=BASE_ENTITIES, kind="measured")
    _data = pd.concat([_proj.assign(kind="line"), _measured, _cross], ignore_index=True)

    _color, _dash = series_enc(_proj.series)
    _plain, _ = series_enc(_proj.series, legend=False)
    _x = alt.X("entities:Q", title="Number of entities (log)",
               scale=alt.Scale(type="log", domain=[50, 100000]),
               axis=alt.Axis(values=[100, 1000, 10000, 100000], format="~s"))
    _y = alt.Y("seconds:Q", title="Seconds per game (log)", scale=alt.Scale(type="log", domain=[0.01, 100]),
               axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100], format="~g"))

    def _only(kind):
        return alt.Chart().transform_filter(alt.datum.kind == kind)

    _now = alt.Chart().mark_rule(color="#8c8c8c", strokeDash=[6, 4], strokeWidth=1.5).encode(
        x=alt.datum(BASE_ENTITIES))
    _lines = _only("line").mark_line(clip=True).encode(_x, _y, color=_color, strokeDash=_dash,
        tooltip=[alt.Tooltip("series:N", title="Model"), alt.Tooltip("entities:Q", title="Entities", format=","),
                 alt.Tooltip("seconds:Q", title="s/game", format=".3f")])
    _pts = _only("measured").mark_point(size=110).encode(_x, _y, color=_plain,
        tooltip=[alt.Tooltip("series:N", title="Model"), alt.Tooltip("seconds:Q", title="Measured s/game", format=".3f")])
    _xpt = _only("cross").mark_point(shape="circle", filled=False, size=260, strokeWidth=2, color="#191919").encode(_x, _y)
    _xlab = _only("cross").mark_text(dy=-22, fontSize=16).encode(_x, _y, text="label:N")

    fig_entity_scaling = alt.layer(_now, _lines, _pts, _xpt, _xlab, data=_data).properties(width=380, height=280).facet(
        column=alt.Column("size:N", sort=list(SIZE_LABEL.values()))
    )
    fig_entity_scaling
    return


if __name__ == "__main__":
    app.run()
