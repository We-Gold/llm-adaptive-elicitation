import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import yaml

    return alt, mo, np, os, pd, yaml


@app.cell
def _(mo, os):
    SETTING_LABEL = {"new_questions": "New questions", "new_countries": "New countries"}

    # Start from the setting in FIGURE_SETTING, so `make bundle` can export the figures for each
    setting_pick = mo.ui.radio(options={v: k for k, v in SETTING_LABEL.items()},
                               value=SETTING_LABEL[os.environ.get("FIGURE_SETTING", "new_questions")],
                               inline=True, label="Test setting")

    return SETTING_LABEL, setting_pick


@app.cell
def _(mo, setting_pick):
    mo.vstack([
        mo.md(r"""
    # Presentation figures

    Slide-ready plots and tables, read from the tables `make report` writes under `results/` (so they
    show exactly what the reports show). The toggle switches every test figure between the two settings:
    *new questions* holds out questions the models never trained on, *new countries* holds out countries.
    Each chart's `...` menu saves it as PNG or SVG.

    Lines are means over seeds; bands span the seeds (lowest to highest). Where a model has only one seed
    so far, its band is that run's 95% bootstrap interval instead.
    """),
        setting_pick,
    ])
    return


@app.cell
def _(mo, pd):
    ROOT = mo.notebook_dir().parent
    RESULTS = ROOT / "results"
    OUT = ROOT / "outputs"

    SIZE_LABEL = {"llama1b": "Llama-3.2-1B", "llama8b": "Llama-3.1-8B"}
    TABLE_SIZE = "llama8b"  # size shown in the compact step-by-step tables
    BASE_ENTITIES = 195  # the entity count every run was measured at
    APPROACHES = {"explicit": "Explicit", "implicit": "Implicit", "sequence": "Sequence"}

    # Name each model, an approach under a rule for choosing questions: every approach by information about the
    # country, and sequence also by Wang et al.'s target-directed rule, which makes it their full method
    MODELS = {("explicit", "country_ig"): "Explicit", ("implicit", "country_ig"): "Implicit",
              ("sequence", "country_ig"): "Sequence", ("sequence", "target_ig"): "Wang et al."}

    def with_series(df):
        """Keep the rows of the models in MODELS, and return them labeled with their series."""

        rules = df["rule"] if "rule" in df else pd.Series("country_ig", index=df.index)
        series = [MODELS.get((a, r)) for a, r in zip(df.approach, rules)]

        return df.assign(series=series, rule=rules)[[s is not None for s in series]]

    def table(experiment, name):
        """Read a CSV table of an experiment's report, or return an empty frame if it has none yet."""

        path = RESULTS / experiment / name

        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    return APPROACHES, BASE_ENTITIES, MODELS, OUT, ROOT, SIZE_LABEL, TABLE_SIZE, table, with_series


@app.cell
def _(ROOT, mo):
    # Warn about planned runs that hadn't finished when the report was written: the report leaves them out, and so
    # do these figures
    _missing = [exp for exp in ("main", "rule") if (ROOT / "results" / exp / "REPORT.md").exists()
                and "**Not finished, so left out:**" in (ROOT / "results" / exp / "REPORT.md").read_text()]

    mo.callout(mo.md("Some runs of " + " and ".join(f"`{m}`" for m in _missing) + " weren't finished when the "
                     "report was written, so they're left out (the report lists them)."),
               kind="warn") if _missing else None

    return


@app.cell
def _(alt):
    # Color the series with categorical slots 1-3 of the validated reference palette, plus neutral references
    SERIES = ["Explicit", "Implicit", "Sequence", "Wang et al.", "Random", "Exact"]
    COLORS = ["#257de0", "#f47230", "#00b894", "#9b59d0", "#8c8c8c", "#191919"]
    DASHES = [[1, 0], [1, 0], [1, 0], [1, 0], [6, 4], [2, 3]]
    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

    color_scale = alt.Scale(domain=SERIES, range=COLORS)

    # Render "Save as PNG" in each chart's menu at 4x the on-screen size (SVG is vector already)
    alt.renderers.set_embed_options(scaleFactor=4)

    def series_enc(present, legend=True):
        """Return color and dash channels keyed to the series in this chart, so the legend lists only those."""

        keep = [s for s in SERIES if s in set(present)]
        leg = alt.Legend(title=None, symbolType="stroke", symbolOpacity=1) if legend else None
        color = alt.Color("series:N", scale=alt.Scale(domain=keep, range=[COLORS[SERIES.index(s)] for s in keep]),
                          legend=leg)
        dash = alt.StrokeDash("series:N", scale=alt.Scale(domain=keep, range=[DASHES[SERIES.index(s)] for s in keep]),
                              legend=leg)

        return color, dash

    @alt.theme.register("slides", enable=True)
    def _slides():
        """Return the slide theme: large type, muted axes and top legends."""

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

    MODEL_SERIES = SERIES[:4]

    return COLORS, MODEL_SERIES, MUTED, SERIES, TEXT, color_scale, series_enc


@app.cell
def _(MODEL_SERIES, MUTED, SERIES, TEXT, alt, pd):
    def chart_table(df, muted_rows=(), rules_after=(), bold=(), font=17, row_h=38, pad=14):
        """Draw a DataFrame of strings as a booktabs-style Altair table (exports like any chart).

        muted_rows: row indices drawn in grey (reference rows); rules_after: row indices followed by a
        thin rule; bold: (row index, column name) cells to emphasize.
        """

        # Size each column to its widest cell, and place the columns side by side
        cols = list(df.columns)
        widths = [0.58 * font * max(len(str(v)) for v in [c, *df[c]]) + 2 * pad for c in cols]
        widths = [max(w, 3.2 * font) for w in widths]
        lefts = [sum(widths[:j]) for j in range(len(cols))]
        total_w, total_h = sum(widths), row_h * (len(df) + 1)

        cells = []

        # Add each column's header cell and its body cells
        for j, c in enumerate(cols):
            left = j == 0
            x = lefts[j] + pad if left else lefts[j] + widths[j] - pad
            cells.append({"x": x, "y": row_h / 2, "text": str(c), "left": left, "bold": True, "ink": TEXT})

            # Add the column's body cells, greying the reference rows
            for i, v in enumerate(df[c]):
                cells.append({"x": x, "y": row_h * (i + 1.5), "text": str(v), "left": left,
                              "bold": (i, c) in bold, "ink": MUTED if i in muted_rows else TEXT})

        cells = pd.DataFrame(cells)

        def _text(left, is_bold):
            """Draw the cells with one alignment and weight."""

            sub = cells[(cells.left == left) & (cells.bold == is_bold)]
            return alt.Chart(sub).mark_text(
                align="left" if left else "right", baseline="middle", fontSize=font,
                fontWeight="bold" if is_bold else "normal",
            ).encode(alt.X("x:Q", scale=None), alt.Y("y:Q", scale=None), alt.Color("ink:N", scale=None), text="text:N")

        # Draw heavy rules at the top, below the header and at the bottom, and light ones after the given rows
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
        """Draw a compact table with one row per series and one column per step, the best model per column in bold,
        and return it as a chart."""

        # Pivot to one row per series and one column per step
        sub = long[long[step_col].isin(steps)]
        wide = sub.pivot(index="series", columns=step_col, values=value_col)
        wide = wide.loc[[s for s in SERIES if s in wide.index], steps]
        bold = set()

        # Bold the best models of each step
        for k in steps:
            # Bold every model tied with the best on the displayed value, and nothing if all models tie
            shown = wide.loc[[s for s in MODEL_SERIES if s in wide.index], k].map(fmt)
            target = fmt(wide.loc[shown.index, k].max() if best == "max" else wide.loc[shown.index, k].min())
            winners = shown.index[shown == target]

            # Bold the winners only when some model falls short of them
            if len(winners) < len(shown):
                bold.update((list(wide.index).index(w), str(k)) for w in winners)

        # Format the values as strings
        out = pd.DataFrame({corner: wide.index})

        # Add a column of formatted values per step
        for k in steps:
            out[str(k)] = [fmt(v) for v in wide[k]]

        # Mute the reference rows, and set them off with a rule
        refs = [i for i, s in enumerate(wide.index) if s not in MODEL_SERIES]
        rules = (min(refs) - 1,) if refs else ()

        return chart_table(out, muted_rows=refs, rules_after=rules, bold=bold)

    return chart_table, steps_table


@app.cell
def _(pd):
    def over_seeds(df, keys, value, lo, hi):
        """Average value over seeds for each group of keys, with a band from the lowest to the highest seed, and
        return one row per group; a group with one seed keeps its run's bootstrap interval (lo, hi). n_seeds counts
        the seeds."""

        def _one(group):
            """Return one group's mean, band and seed count."""

            several = len(group) > 1

            return pd.Series({value: group[value].mean(),
                              "lo": group[value].min() if several else group[lo].iloc[0],
                              "hi": group[value].max() if several else group[hi].iloc[0],
                              "n_seeds": len(group)})

        return df.groupby(keys, sort=False)[[value, lo, hi]].apply(_one).reset_index()

    def seed_spread(values, fmt):
        """Format the mean, and the seeds' range if they differ when formatted: '0.68 (0.64–0.75)'."""

        values = list(values)

        # Show only the mean when the seeds agree once formatted
        if len(values) == 1 or fmt(min(values)) == fmt(max(values)):
            return fmt(sum(values) / len(values))

        return f"{fmt(sum(values) / len(values))} ({fmt(min(values))}–{fmt(max(values))})"

    return over_seeds, seed_spread


@app.cell
def _(APPROACHES, SIZE_LABEL, over_seeds, pd, setting_pick, table):
    # Gather experiment 1's data per (size, approach, answered questions), from main's context runs
    def _context():
        """Return the IG ratio and Spearman of every model over seeds, with random choice as a reference."""

        ctx = table("main", "context.csv")
        ctx = ctx[ctx.setting == setting_pick.value]
        models = ctx[ctx.approach.isin(APPROACHES)]
        ig = over_seeds(models, ["backbone", "approach", "n_context"], "ig_ratio", "ig_ratio_lo", "ig_ratio_hi")
        sp = over_seeds(models, ["backbone", "approach", "n_context"], "spearman", "spearman_lo", "spearman_hi")
        out = ig.merge(sp.rename(columns={"lo": "sp_lo", "hi": "sp_hi"}).drop(columns="n_seeds"),
                       on=["backbone", "approach", "n_context"])
        out["series"] = out.approach.map(APPROACHES)

        # Take random choice from the exact reference's rows, since it doesn't depend on the model, and show it in
        # every size's panel
        refs = ctx[ctx.approach == "exact"]
        rand = over_seeds(refs, ["n_context"], "random_ratio", "random_ratio_lo", "random_ratio_hi").rename(
            columns={"random_ratio": "ig_ratio"}).assign(series="Random", spearman=0.0)
        rand = pd.concat([rand.assign(backbone=size) for size in out.backbone.unique()])
        out = pd.concat([out, rand], ignore_index=True)
        out["size"] = out.backbone.map(SIZE_LABEL)

        return out

    context = _context()

    return (context,)


@app.cell
def _(SIZE_LABEL, over_seeds, pd, setting_pick, table, with_series):
    # Gather experiment 2's data per (size, model, questions asked), each model choosing its own questions
    def _play():
        """Return the countries left and the share identified for every model over seeds, with random and exact
        choice as references."""

        play = table("main", "play.csv")
        play = play[play.setting == setting_pick.value]
        models = with_series(play[play.chooser == "model"])
        keys = ["backbone", "series", "n_selected"]
        out = over_seeds(models, keys, "n_consistent", "n_consistent_lo", "n_consistent_hi")
        ident = over_seeds(models, keys, "identified", "identified_lo", "identified_hi")
        out = out.merge(ident.rename(columns={"lo": "id_lo", "hi": "id_hi"}).drop(columns="n_seeds"), on=keys)

        refs = []

        # Add random and exact choice with the exact elicitor to every size's panel, as model-free references
        for chooser, series in (("random", "Random"), ("model", "Exact")):
            rows = play[(play.approach == "exact") & (play.chooser == chooser) & (play.get("rule", "country_ig") == "country_ig")]
            ref = over_seeds(rows, ["n_selected"], "n_consistent", "n_consistent_lo", "n_consistent_hi")
            ref_id = over_seeds(rows, ["n_selected"], "identified", "identified_lo", "identified_hi")
            ref = ref.merge(ref_id.rename(columns={"lo": "id_lo", "hi": "id_hi"}).drop(columns="n_seeds"),
                            on="n_selected")
            refs += [ref.assign(series=series, backbone=size) for size in out.backbone.unique()]

        out = pd.concat([out, *refs], ignore_index=True)
        out["size"] = out.backbone.map(SIZE_LABEL)

        return out

    play = _play()

    return (play,)


@app.cell
def _(SIZE_LABEL, setting_pick, table, with_series):
    # Gather the cost of a whole run of games per game, with each model choosing its own questions. Setup counts
    # the model load and, for explicit, building its country x question table (even when it was loaded from cache).
    def _costs():
        """Return each model's seconds per game, setup spread over the games, and its forward passes."""

        # Spread the setup over the run's games
        costs = table("main", "costs.csv")
        costs = with_series(costs[(costs.setting == setting_pick.value) & (costs.chooser == "model")]).copy()
        costs["setup"] = costs[["setup_s", "table_s"]].max(axis=1)
        costs["seconds"] = costs.s_per_game + costs.setup / costs.n_trials

        # Average over seeds
        out = costs.groupby(["backbone", "series"], sort=False).agg(
            seconds=("seconds", "mean"), game_s=("s_per_game", "mean"), setup=("setup", "mean"),
            select_s=("select_s_per_game", "mean"), target_s=("target_s_per_game", "mean"),
            passes=("passes_per_game", "mean"), n_trials=("n_trials", "first")).reset_index()
        out["size"] = out.backbone.map(SIZE_LABEL)

        return out

    costs = _costs()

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
    # Compare the reported and reproduced target accuracy after 4 questions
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

    **Shows:** how each choice of the training setup was made, on the validation split with Llama-3.2-1B
    (learning rate also with 8B), and the settings that resulted.

    - **Training format:** implicit and sequence learn much better from whole transcripts of a country's
      answers than from single answers.
    - **Learning rate:** the lowest validation loss of 1e-4, 3e-4 and 1e-3.
    - **Label smoothing** helps explicit rank questions, and doesn't help the other two.
    """)
    return


@app.cell
def _(APPROACHES, chart_table, pd, table):
    # Score each (approach, format) at its lowest-val-loss lr by val IG ratio in each setting
    _train = table("training_format", "training.csv")
    _ctx = table("training_format", "context_summary.csv")
    _best = _train.loc[_train.groupby(["approach", "format"]).best_val_loss.idxmin(), ["approach", "format", "lr"]]
    _rows = []

    # Add a row per approach and format, at its best learning rate
    for _, _b in _best.iterrows():
        _c = _ctx[(_ctx.approach == _b.approach) & (_ctx.format == _b.format) & (_ctx.lr == _b.lr)].set_index("setting")
        _rows.append({"Model": APPROACHES[_b.approach], "Format": _b.format, "lr": f"{_b.lr:.0e}".replace("e-0", "e-"),
                      "IG ratio (new questions)": f"{_c.ig_ratio['new_questions']:.2f}",
                      "IG ratio (new countries)": f"{_c.ig_ratio['new_countries']:.2f}"})

    # Bold the transcript rows
    _tbl = pd.DataFrame(_rows)
    table_format = chart_table(_tbl, rules_after=(1,),
                               bold={(i, c) for i, r in _tbl.iterrows() if r.Format == "transcript"
                                     for c in ("IG ratio (new questions)", "IG ratio (new countries)")})
    table_format

    return


@app.cell
def _(APPROACHES, ROOT, SIZE_LABEL, chart_table, pd, yaml):
    # Show tune_lr's learning rate decision, by the lowest val loss
    _lrs = yaml.safe_load((ROOT / "results" / "tune_lr" / "decisions.yaml").read_text())
    _tbl = pd.DataFrame([{"Learning rate": SIZE_LABEL[size],
                          **{APPROACHES[a]: f"{v['lr']:.0e}".replace("e-0", "e-") for a, v in per.items()}}
                         for size, per in _lrs.items()])

    table_lr = chart_table(_tbl)
    table_lr

    return


@app.cell
def _(APPROACHES, chart_table, pd, table):
    # Compare val IG ratio and Spearman with and without label smoothing, per approach
    _ctx = table("label_smoothing", "context_summary.csv")
    _rows = []

    # Add a row per approach with and without smoothing
    for _a, _label in APPROACHES.items():
        for _s in (0.0, 0.1):
            _c = _ctx[(_ctx.approach == _a) & (_ctx.label_smoothing == _s)].set_index("setting")
            _rows.append({"Model": _label, "Smoothing": f"{_s:g}",
                          "IG ratio (new Qs)": f"{_c.ig_ratio['new_questions']:.2f}",
                          "IG ratio (new countries)": f"{_c.ig_ratio['new_countries']:.2f}",
                          "Spearman (new Qs)": f"{_c.spearman['new_questions']:.2f}",
                          "Spearman (new countries)": f"{_c.spearman['new_countries']:.2f}"})

    table_smoothing = chart_table(pd.DataFrame(_rows), rules_after=(1, 3))
    table_smoothing

    return


@app.cell
def _(APPROACHES, OUT, SIZE_LABEL, chart_table, pd, table, yaml):
    # List the settings main trained with, from each (size, approach)'s seed-0 model's config
    def _settings(cfg):
        """Return a training config's settings as display strings."""

        approach, lora, optim = cfg["approach"], cfg["backbone"]["lora"], cfg["optim"]

        return {
            "Format": approach.get("format") or "–",
            "Learning rate": f"{optim['lr']:.0e}".replace("e-0", "e-"),
            "Label smoothing": f"{approach.get('label_smoothing', 0):g}",
            "Max history length": str(approach.get("history", {}).get("max_len", "–")),
            "Steps (max)": str(optim["max_steps"]),
            "Batch size": str(optim["batch_size"]),
            "Weight decay": f"{optim['weight_decay']:g}",
            "LoRA r / α / dropout": f"{lora['r']} / {lora['lora_alpha']} / {lora['lora_dropout']:g}",
            "LoRA modules": ", ".join(lora["target_modules"]),
        }

    def _hparam_table():
        """Return one column of settings per approach, joining the sizes' values where they differ."""

        train = table("main", "training.csv")
        cols = {}

        # Collect each approach's settings across the sizes
        for approach, label in APPROACHES.items():
            per_size = [_settings(yaml.safe_load((OUT / run / "config.yaml").read_text()))
                        for size in SIZE_LABEL
                        for run in train[(train.backbone == size) & (train.approach == approach)
                                         & (train.seed == 0)].run]
            # Show "1B / 8B" only where the sizes differ
            cols[label] = {k: " / ".join(dict.fromkeys(s[k] for s in per_size)) for k in per_size[0]}

        return pd.DataFrame(cols).rename_axis("").reset_index()

    table_hparams = chart_table(_hparam_table())
    table_hparams

    return


@app.cell
def _(APPROACHES, COLORS, SERIES, SIZE_LABEL, alt, pd, table):
    # Gather main's loss curves, with training loss averaged over each validation interval so both share one grid
    def _curves():
        """Return the training and validation loss of each (size, approach, step), averaged over seeds, with a band
        from the lowest to the highest seed."""

        curves = table("main", "training_curves.csv")
        rows = []

        # Average each run's training loss over the steps since its previous validation
        for _, run in curves.groupby("run"):
            run = run.sort_values("step")
            val = run.dropna(subset=["val/loss"])
            bins = pd.cut(run.step, [0, *val.step], right=True, labels=list(val.step))
            train = run.dropna(subset=["train/loss"]).groupby(bins[run["train/loss"].notna()],
                                                               observed=True)["train/loss"].mean()
            keys = run.iloc[0][["backbone", "approach", "seed"]].to_dict()
            rows += [{**keys, "step": s, "split": "Training", "loss": v} for s, v in train.items()]
            rows += [{**keys, "step": s, "split": "Validation", "loss": v} for s, v in zip(val.step, val["val/loss"])]

        long = pd.DataFrame(rows)
        out = long.groupby(["backbone", "approach", "split", "step"]).loss.agg(
            loss="mean", lo="min", hi="max", n_seeds="count").reset_index()
        out["size"] = out.backbone.map(SIZE_LABEL)
        out["series"] = out.approach.map(APPROACHES)

        return out

    _data = _curves()

    # Color by approach, as in every other figure, and dash the training loss
    _keep = [s for s in SERIES if s in set(_data.series)]
    _color = alt.Color("series:N", legend=None,
                       scale=alt.Scale(domain=_keep, range=[COLORS[SERIES.index(s)] for s in _keep]))
    _dash = alt.StrokeDash("split:N", title=None, scale=alt.Scale(domain=["Training", "Validation"],
                                                                  range=[[6, 4], [1, 0]]),
                           legend=alt.Legend(symbolType="stroke", symbolStrokeColor="#191919"))
    _x = alt.X("step:Q", title="Training step", axis=alt.Axis(
        tickCount=3, labelExpr="datum.value == 0 ? '0' : format(datum.value / 1000, '~g') + 'k'"))
    _y = alt.Y("loss:Q", title="Loss", scale=alt.Scale(zero=False))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("size:N", title="Size"),
            alt.Tooltip("split:N", title="Split"), alt.Tooltip("step:Q", title="Step"),
            alt.Tooltip("loss:Q", title="Loss", format=".3f"), alt.Tooltip("n_seeds:Q", title="Seeds")]

    # Draw the seed bands and the mean lines, one panel per approach and size, each with its own step range
    _band = alt.Chart().mark_area(opacity=0.15).encode(_x, alt.Y("lo:Q"), alt.Y2("hi:Q"), color=_color,
                                                       detail="split:N")
    _line = alt.Chart().mark_line(strokeWidth=2.5).encode(_x, _y, color=_color, strokeDash=_dash, tooltip=_tip)

    fig_training = alt.layer(_band, _line, data=_data).properties(width=230, height=170).facet(
        column=alt.Column("series:N", sort=list(APPROACHES.values()), title=None),
        row=alt.Row("size:N", sort=list(SIZE_LABEL.values()), title=None),
    ).resolve_scale(x="independent")
    fig_training

    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Experiment 1: question quality given the same history

    **Question:** given the same answered questions, how good is the next question each model picks?
    Every model sees the same random histories of 0–15 answered questions and is scored against the
    exact information gain (the summary table averages 0–10, as the reports do). All models choose by the information gain about the country.

    **Shows:** implicit and sequence rank the candidate questions much better than explicit at both
    sizes. Their *top* pick isn't reliably better at 1B, where seeds differ as much as approaches do.
    8B helps most on new questions, and most for explicit.
    """)
    return


@app.cell
def _(SIZE_LABEL, alt, context, series_enc):
    # Encode the axis and tooltips
    _x = alt.X("n_context:Q", title="Answered questions", axis=alt.Axis(values=[0, 3, 6, 9, 12, 15]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_context:Q", title="Answered"),
            alt.Tooltip("ig_ratio:Q", title="IG ratio", format=".3f"),
            alt.Tooltip("lo:Q", title="Band low", format=".3f"),
            alt.Tooltip("hi:Q", title="Band high", format=".3f"),
            alt.Tooltip("n_seeds:Q", title="Seeds")]

    # Draw the seed bands, the mean lines and the points, without bands or points for random choice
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
        context[context.backbone == TABLE_SIZE], "n_context", "ig_ratio", [0, 3, 6, 10, 15],
        corner="Answered questions", fmt=lambda v: f"{v:.2f}",
    )
    table_ig_ratio

    return


@app.cell
def _(MUTED, SIZE_LABEL, alt, context, series_enc):
    # Leave out random choice, which has no ranking to correlate
    _models = context[context.series != "Random"]
    _color, _dash = series_enc(_models.series)
    _plain, _ = series_enc(_models.series, legend=False)
    _x = alt.X("n_context:Q", title="Answered questions", axis=alt.Axis(values=[0, 3, 6, 9, 12, 15]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_context:Q", title="Answered"),
            alt.Tooltip("spearman:Q", title="Spearman", format=".3f")]

    # Draw a zero line, the seed bands, the mean lines and the points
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
def _(APPROACHES, SETTING_LABEL, SIZE_LABEL, chart_table, pd, seed_spread, table):
    # Average over 0-10 answered questions, per size, approach and setting: mean over seeds (range over seeds)
    _summary = table("main", "context_summary.csv")
    _rows, _rules = [], []

    # Add a row per size and approach, with a rule after each size
    for _size, _size_label in SIZE_LABEL.items():
        # Add a row per approach that ran at this size
        for _a, _label in APPROACHES.items():
            _r = _summary[(_summary.backbone == _size) & (_summary.approach == _a)]

            # Skip approaches with no runs at this size
            if _r.empty:
                continue

            _row = {"Mean over 0–10 answered": f"{_label} ({_size_label.split('-')[-1]})", "Seeds": str(_r.seed.nunique())}

            # Add the IG ratio and Spearman of each setting
            for _s, _s_label in SETTING_LABEL.items():
                _rs = _r[_r.setting == _s]
                _row[f"IG ratio ({_s_label.lower()})"] = seed_spread(_rs.ig_ratio, lambda v: f"{v:.2f}")
                _row[f"Spearman ({_s_label.lower()})"] = seed_spread(_rs.spearman, lambda v: f"{v:.2f}")

            _rows.append(_row)

        _rules.append(len(_rows) - 1)

    table_context_summary = chart_table(pd.DataFrame(_rows), rules_after=tuple(_rules[:-1]))
    table_context_summary

    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Experiment 2: playing full games

    **Question:** when each model picks all 10 questions itself, how quickly does it narrow down the
    hidden country, and at what cost?

    **Wang et al.** is their full method: sequence training with their target-directed rule. **Sequence**
    is the same training with the country rule; it learns the same function as implicit from 0/1 labels,
    so it checks whether implicit's exact soft labels matter.

    **Shows:** every model narrows the candidates far faster than random questions. At 1B the three
    approaches overlap; at 8B all three reach about 2.5 countries left on new questions. Explicit is
    about 10× cheaper per run with 195 countries, but its table grows with the number of entities while
    implicit's cost does not, so implicit wins beyond a few thousand entities.
    """)
    return


@app.cell
def _(SIZE_LABEL, alt, play, series_enc):
    # Encode the axes and tooltips
    _x = alt.X("n_selected:Q", title="Questions asked", axis=alt.Axis(values=[0, 2, 4, 6, 8, 10]))
    _y = alt.Y("n_consistent:Q", title="Countries remaining", scale=alt.Scale(type="log", domain=[1, 200]),
               axis=alt.Axis(values=[1, 3, 10, 30, 100]))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("n_selected:Q", title="Asked"),
            alt.Tooltip("n_consistent:Q", title="Countries left", format=".1f"),
            alt.Tooltip("lo:Q", title="Band low", format=".1f"),
            alt.Tooltip("hi:Q", title="Band high", format=".1f"),
            alt.Tooltip("identified:Q", title="Identified", format=".0%"),
            alt.Tooltip("n_seeds:Q", title="Seeds")]

    # Draw the seed bands, the mean lines and the points, without points for the references
    _color, _dash = series_enc(play.series)
    _plain, _ = series_enc(play.series, legend=False)
    _band = alt.Chart().mark_area(opacity=0.15).encode(_x, alt.Y("lo:Q"), alt.Y2("hi:Q"), color=_color)
    _line = alt.Chart().mark_line().encode(_x, _y, color=_color, strokeDash=_dash)
    _pts = alt.Chart().mark_point().encode(_x, _y, color=_plain, tooltip=_tip).transform_filter(
        "datum.series != 'Random' && datum.series != 'Exact'"
    )

    fig_play = alt.layer(_band, _line, _pts, data=play).facet(column=alt.Column("size:N", sort=list(SIZE_LABEL.values())))
    fig_play

    return


@app.cell
def _(TABLE_SIZE, play, steps_table):
    table_play_steps = steps_table(
        play[play.backbone == TABLE_SIZE], "n_selected", "n_consistent", [0, 2, 4, 6, 8, 10],
        corner="Questions asked", fmt=lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}", best="min",
    )
    table_play_steps

    return


@app.cell
def _(SIZE_LABEL, chart_table, pd, play):
    # Take each model's row after the last question, per size
    _last = play[play.n_selected == play.n_selected.max()]
    _rows, _rules = [], []

    # Add a row per size and model, with a rule after each size
    for _size in SIZE_LABEL.values():
        # Add a row per model at this size
        for _series in ["Explicit", "Implicit", "Sequence", "Wang et al."]:
            _r = _last[(_last["size"] == _size) & (_last.series == _series)]

            # Add the model only when it ran at this size
            if len(_r):
                _rows.append((f"{_series} ({_size.split('-')[-1]})", _r.iloc[0]))

        _rules.append(len(_rows) - 1)

    # Add the references once
    for _series in ["Random", "Exact"]:  # model-independent: identical at both sizes, so show the first found
        _r = _last[_last.series == _series]

        # Add the reference when it ran
        if len(_r):
            _rows.append((_series, _r.iloc[0]))

    _tbl = pd.DataFrame({
        "After 10 questions": [n for n, _ in _rows],
        "Seeds": [f"{r.n_seeds:.0f}" for _, r in _rows],
        # Mean over seeds (range), as in the other tables; with one seed, its bootstrap interval in brackets
        "Identified": [f"{r.identified * 100:.0f}% " + (f"({r.id_lo * 100:.0f}–{r.id_hi * 100:.0f}%)" if r.n_seeds > 1
                       else f"[{r.id_lo * 100:.0f}, {r.id_hi * 100:.0f}]") for _, r in _rows],
        "Countries left": [f"{r.n_consistent:.1f} " + ("" if f"{r.lo:.1f}" == f"{r.hi:.1f}" else f"({r.lo:.1f}–{r.hi:.1f})" if r.n_seeds > 1
                           else f"[{r.lo:.1f}, {r.hi:.1f}]") for _, r in _rows],
    })

    _refs = [i for i, (n, _) in enumerate(_rows) if n in ("Random", "Exact")]
    table_play = chart_table(_tbl, muted_rows=_refs, rules_after=tuple(_rules))
    table_play

    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Predicting the target questions

    **Shows:** identifying the country barely improves the models' predictions of the held-out targets.
    Most answers are no, so always answering no is already about 86% accurate; AUROC (how well the
    predictions separate yes from no, 0.5 is chance) shows the difference. With the exact chooser the
    country is identified in about 99% of games, yet the models stay far below the exact method's 1.0.
    For explicit, its table at the true country (*country known*) shows why: even knowing the country,
    it doesn't know the answers well, least of all for new questions.
    """)
    return


@app.cell
def _(MODELS, SIZE_LABEL, chart_table, mo, pd, seed_spread, setting_pick, table, with_series):
    # Load target AUROC before any question and after the last one, and with the country known
    _play = table("main", "play.csv")
    _play = _play[(_play.setting == setting_pick.value) & (_play.n_selected.isin([0, _play.n_selected.max()]))]
    _known = table("main", "known_country.csv")
    _known = _known[_known.setting == setting_pick.value] if not _known.empty else _known
    _fmt = lambda v: f"{v:.2f}"  # noqa: E731
    _rows, _rules = [], []

    # Add a row per size and model, with a rule after each size
    for _size, _size_label in SIZE_LABEL.items():
        # Add a row per model that ran at this size
        for (_a, _rule), _label in MODELS.items():
            _r = with_series(_play)
            _r = _r[(_r.backbone == _size) & (_r.series == _label)]

            # Skip models with no runs at this size
            if _r.empty:
                continue

            _at = lambda chooser, n: _r[(_r.chooser == chooser) & (_r.n_selected == n)].auroc  # noqa: E731
            _k = _known[(_known.backbone == _size) & (_known.approach == _a)] if not _known.empty else _known
            # Leave out Wang et al.'s other columns: it is the sequence model, so only its own choices differ from
            # Sequence's row
            _same = _rule != "country_ig"
            _rows.append({"Target AUROC": f"{_label} ({_size_label.split('-')[-1]})",
                          "No questions": "–" if _same else seed_spread(_at("model", 0), _fmt),
                          "10, model's choice": seed_spread(_at("model", _r.n_selected.max()), _fmt),
                          "10, exact choice": "–" if _same else seed_spread(_at("exact", _r.n_selected.max()), _fmt),
                          "Country known": seed_spread(_k.auroc, _fmt) if len(_k) else "–"})

        _rules.append(len(_rows) - 1)

    # Add the exact reference, and the accuracy of always answering no
    _always_no = _play[_play.n_selected == 0].always_no.mean()
    _exact0 = _play[(_play.approach == "exact") & (_play.chooser == "model") & (_play.n_selected == 0)
                    & (_play.get("rule", "country_ig") == "country_ig")].auroc
    _rows.append({"Target AUROC": "Exact", "No questions": seed_spread(_exact0, _fmt), "10, model's choice": "1.00",
                  "10, exact choice": "1.00", "Country known": "1.00"})

    table_targets = chart_table(pd.DataFrame(_rows), rules_after=tuple(_rules), muted_rows=(len(_rows) - 1,))
    mo.vstack([mo.md(f"Always answering no is {_always_no:.0%} accurate in this setting. Seeds: mean (range)."),
               table_targets])

    return


@app.cell
def _(SERIES, SIZE_LABEL, alt, color_scale, costs):
    # Encode the axes and tooltips
    _x = alt.X("series:N", title=None, sort=SERIES[:4], axis=alt.Axis(labelAngle=0, labelFontSize=16))
    _y = alt.Y("seconds:Q", title="Seconds per game (log)", scale=alt.Scale(type="log", domain=[0.01, 100]),
               axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100], format="~g"))
    _tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("seconds:Q", title="Per game, setup included", format=".3f"),
            alt.Tooltip("game_s:Q", title="Playing", format=".3f"),
            alt.Tooltip("select_s:Q", title="of which choosing", format=".3f"),
            alt.Tooltip("target_s:Q", title="of which predicting targets", format=".3f"),
            alt.Tooltip("setup:Q", title="Setup (s, once)", format=".1f"),
            alt.Tooltip("passes:Q", title="Forward passes / game", format=",.0f")]

    # Draw a bar per model, labeled with its seconds per game
    _bars = alt.Chart().mark_bar(size=56, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        _x, _y, alt.Y2(datum=0.01), color=alt.Color("series:N", scale=color_scale, legend=None), tooltip=_tip
    )
    _text = alt.Chart().mark_text(dy=-12).encode(
        _x, _y, text=alt.Text("label:N")
    ).transform_calculate(label="datum.seconds < 1 ? format(datum.seconds, '.2f') + ' s' : format(datum.seconds, '.1f') + ' s'")

    fig_cost = alt.layer(_bars, _text, data=costs).properties(width=400, height=280).facet(
        column=alt.Column("size:N", sort=list(SIZE_LABEL.values()))
    )
    fig_cost

    return


@app.cell
def _(BASE_ENTITIES, SIZE_LABEL, alt, costs, np, pd, series_enc):
    # Project seconds per game as the entity set grows, at the measured number of games (100) and questions.
    # Explicit: its table (entities x questions passes) and its exact-Bayes loop both scale with the entities.
    # Implicit: its prompts never list the entities, so its measured cost per game stays fixed.
    _entities = np.unique(np.round(np.logspace(np.log10(50), 5, 60)).astype(int))
    _rows = []

    # Scale explicit's measured seconds with the entities, and keep implicit's fixed
    for _, _c in costs[costs.series.isin(["Explicit", "Implicit"])].iterrows():
        _scale = _entities / BASE_ENTITIES
        _sec = _c.seconds * _scale if _c.series == "Explicit" else np.full(len(_scale), _c.seconds)
        _rows.append(pd.DataFrame({"size": _c["size"], "series": _c.series, "entities": _entities, "seconds": _sec}))

    _proj = pd.concat(_rows, ignore_index=True)

    _cross = []

    # Solve for the entity count where the two costs meet, per size
    for _size, _g in costs.groupby("size"):
        # Skip sizes missing either model
        if not {"Explicit", "Implicit"} <= set(_g.series):
            continue

        _e, _i = _g[_g.series == "Explicit"].iloc[0], _g[_g.series == "Implicit"].iloc[0]
        _n = _i.seconds / (_e.seconds / BASE_ENTITIES)
        _cross.append({"size": _size, "entities": _n, "seconds": _i.seconds, "label": f"≈{_n / 1000:.1f}k"})

    # Combine the projected lines, the measured points and the crossings
    _cross = pd.DataFrame(_cross).assign(kind="cross")
    _measured = costs[costs.series.isin(["Explicit", "Implicit"])][["size", "series", "seconds"]].assign(
        entities=BASE_ENTITIES, kind="measured")
    _data = pd.concat([_proj.assign(kind="line"), _measured, _cross], ignore_index=True)

    # Encode the axes
    _color, _dash = series_enc(_proj.series)
    _plain, _ = series_enc(_proj.series, legend=False)
    _x = alt.X("entities:Q", title="Number of entities (log)",
               scale=alt.Scale(type="log", domain=[50, 100000]),
               axis=alt.Axis(values=[100, 1000, 10000, 100000], format="~s"))
    _y = alt.Y("seconds:Q", title="Seconds per game (log)", scale=alt.Scale(type="log", domain=[0.01, 100]),
               axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100], format="~g"))

    def _only(kind):
        """Start a chart layer showing only the rows of one kind."""
        return alt.Chart().transform_filter(alt.datum.kind == kind)

    # Mark the measured entity count, then draw the lines, the measured points and the crossings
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


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Experiment 3: Wang et al.'s target-directed rule

    **Question:** Wang et al. choose the question that most informs the answers to the *target* questions,
    rather than the one that most narrows down the country. Does that rule do better? (Llama-3.2-1B,
    seed 0, new questions. Sequence under the target rule is Wang et al.'s method.)

    **Shows:** no. The target rule leaves more countries for every model, predicts the targets no better,
    and costs about 12× more per game for implicit and sequence.
    """)
    return


@app.cell
def _(APPROACHES, COLORS, alt, pd, table):
    # Take each model's choices under both rules, and random choice as a reference
    _play = table("rule", "play.csv")
    _models = {**APPROACHES, "exact": "Exact"}
    _rows = _play[_play.chooser == "model"].assign(
        series=lambda d: d.approach.map(_models),
        rule_label=lambda d: d.rule.map({"country_ig": "Country IG", "target_ig": "Target IG (Wang et al.)"}))
    _random = _play[(_play.chooser == "random") & (_play.approach == "exact") & (_play.rule == "country_ig")]

    # Color by model and dash by rule
    _keep = [s for s in _models.values() if s in set(_rows.series)]
    _color = alt.Color("series:N", title=None, scale=alt.Scale(domain=_keep, range=[COLORS[i] for i in
                                                                                      (0, 1, 2, 4)][:len(_keep)]))
    _dash = alt.StrokeDash("rule_label:N", title=None, scale=alt.Scale(
        domain=["Country IG", "Target IG (Wang et al.)"], range=[[1, 0], [6, 4]]),
        legend=alt.Legend(orient="bottom", labelLimit=0, symbolStrokeColor="#191919", symbolType="stroke"))
    _x = alt.X("n_selected:Q", title="Questions asked", axis=alt.Axis(values=[0, 2, 4, 6, 8, 10]))
    _y = alt.Y("n_consistent:Q", title="Countries remaining", scale=alt.Scale(type="log", domain=[1, 200]),
               axis=alt.Axis(values=[1, 3, 10, 30, 100]))

    # Draw the models' lines, and random choice as a labeled grey line
    _lines = alt.Chart(_rows).mark_line().encode(
        _x, _y, color=_color, strokeDash=_dash, detail="rule:N",
        tooltip=[alt.Tooltip("series:N", title="Model"), alt.Tooltip("rule_label:N", title="Rule"),
                 alt.Tooltip("n_selected:Q", title="Asked"),
                 alt.Tooltip("n_consistent:Q", title="Countries left", format=".1f")])
    _rand = alt.Chart(_random).mark_line(color="#8c8c8c", strokeDash=[2, 3]).encode(_x, _y)
    _rand_label = alt.Chart(_random[_random.n_selected == _random.n_selected.max()]).mark_text(
        align="left", dx=8, color="#8c8c8c").encode(_x, _y, text=alt.value("Random"))

    fig_rule = (_rand + _rand_label + _lines).properties(width=460, height=300)
    fig_rule

    return


@app.cell
def _(APPROACHES, chart_table, pd, table):
    # Compare each model under both rules after the last question, with its cost per game
    _play, _costs = table("rule", "play.csv"), table("rule", "costs.csv")
    _last = _play[(_play.chooser == "model") & (_play.n_selected == _play.n_selected.max())]
    _models = {**APPROACHES, "exact": "Exact"}
    _rules = {"country_ig": "Country IG", "target_ig": "Target IG"}
    _rows = []

    # Add a row per model and rule
    for _a, _label in _models.items():
        for _r, _r_label in _rules.items():
            _p = _last[(_last.approach == _a) & (_last.rule == _r)]
            _c = _costs[(_costs.approach == _a) & (_costs.rule == _r) & (_costs.chooser == "model")]

            # Skip model and rule pairs with no play run
            if _p.empty:
                continue

            _p, _c = _p.iloc[0], _c.iloc[0]
            _rows.append({"After 10 questions": _label, "Rule": _r_label,
                          "Countries left": f"{_p.n_consistent:.1f} [{_p.n_consistent_lo:.1f}, {_p.n_consistent_hi:.1f}]",
                          "Identified": f"{_p.identified * 100:.0f}%",
                          "Target accuracy": f"{_p.accuracy:.3f}",
                          "s / game": f"{_c.s_per_game:.2f}" if _c.s_per_game < 10 else f"{_c.s_per_game:.0f}"})

    # Set off each model's pair of rows, and mute the exact reference
    _tbl = pd.DataFrame(_rows)
    table_rule = chart_table(_tbl, rules_after=tuple(range(1, len(_tbl) - 1, 2)),
                             muted_rows=[i for i, r in _tbl.iterrows() if r["After 10 questions"] == "Exact"])
    table_rule

    return


if __name__ == "__main__":
    app.run()
