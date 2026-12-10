import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import random
    import time

    import marimo as mo
    import pandas as pd
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from experiments.bank import CountryBank
    from experiments.elicitors import ExactElicitor
    from experiments.infogain import posterior
    from experiments.paths import ROOT

    return (
        CountryBank,
        OmegaConf,
        ExactElicitor,
        ROOT,
        instantiate,
        mo,
        pd,
        posterior,
        random,
        time,
        torch,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Play the countries game against a trained model

    Think of a country (or pick one below and let the notebook answer for you). The opponent asks yes/no
    questions to find it, choosing each one by its own estimate of the information gain. Next to it you
    see what the **oracle** would ask (exact information gain over the dataset's real answers), and a
    **ground truth** table of the countries that still match every answer given so far.

    Opponents come from the `compare` experiments: each one is loaded exactly as its `play_<model>` run
    loaded it (`outputs/<experiment>/play_<model>/config.yaml`), so it sees the same held-out test
    questions, checkpoint and settings as in the benchmark.

    | opponent | how it picks a question | cost per question |
    |---|---|---|
    | **explicit** | predicted country × question table, then exact Bayes | none (table cached from the play run) |
    | **implicit** | one LLM pass per candidate: how uncertain is its answer? | $n$ passes |
    | **sequence** | how much would the answer sharpen its predictions of the target questions? | $k + n(1 + 2k)$ passes |
    | **oracle** | exact Bayes over the dataset's answers | none |

    Run with `uv run --group experiments marimo edit notebooks/play_live.py`. Without a GPU, implicit
    and especially sequence are slow (an 8B model on CPU needs ~32 GB of RAM); lower *candidates scored
    per turn* to speed them up.
    """)
    return


@app.cell
def _(ROOT):
    MODEL_KINDS = ["explicit", "implicit", "sequence"]

    def find_experiments():
        """Find every experiment under outputs/ with a play run, and return them mapped to
        {opponent: play run config}."""

        found = {}

        # Collect the opponents with a saved play run in each experiment
        for experiment in sorted((ROOT / "outputs").iterdir()):
            # Keep the opponents whose play run saved a config
            plays = {kind: experiment / f"play_{kind}" / "config.yaml" for kind in [*MODEL_KINDS, "oracle"]}
            plays = {kind: path for kind, path in plays.items() if path.exists()}

            # Keep only experiments with at least one play run
            if plays:
                found[experiment.name] = plays

        return found

    EXPERIMENTS = find_experiments()

    return (EXPERIMENTS,)


@app.cell
def _(CountryBank):
    bank = CountryBank.load()
    country_names = [bank.country_name(c) for c in range(bank.n_countries)]

    return bank, country_names


@app.cell
def _(EXPERIMENTS, country_names, mo, torch):
    mo.stop(not EXPERIMENTS, mo.md("**No play runs under `outputs/`.** Run `make experiment EXP=compare` "
                                   "or `make turing-pull` first."))

    # Build the experiment and secret country pickers
    NO_SECRET = "(I'll answer myself)"
    experiment = mo.ui.dropdown(list(EXPERIMENTS), value="compare" if "compare" in EXPERIMENTS else None,
                                label="Experiment")
    secret = mo.ui.dropdown([NO_SECRET, *sorted(country_names)], value=NO_SECRET, searchable=True,
                            label="Secret country")

    # Score every candidate on a GPU; on CPU, a sample keeps the sequence opponent to ~200 passes a turn
    max_candidates = mo.ui.number(start=1, stop=200, value=200 if torch.cuda.is_available() else 20,
                                  label="Candidates scored per turn (LLM opponents)")
    target_seed = mo.ui.number(start=0, stop=10_000, value=0, label="Target question seed")

    return NO_SECRET, experiment, max_candidates, secret, target_seed


@app.cell
def _(EXPERIMENTS, experiment, mo):
    _kinds = [kind for kind in ["explicit", "implicit", "sequence", "oracle"] if kind in EXPERIMENTS[experiment.value]]
    opponent = mo.ui.dropdown(_kinds, value=_kinds[0], label="Opponent")

    return (opponent,)


@app.cell
def _(experiment, max_candidates, mo, opponent, secret, target_seed):
    mo.vstack([
        mo.hstack([experiment, opponent, secret], justify="start", gap=2),
        mo.hstack([max_candidates, target_seed], justify="start", gap=2),
    ])
    return


@app.cell
def _(EXPERIMENTS, OmegaConf, bank, experiment, random, target_seed):
    # Read the split and number of targets from any play run, since every play run of an experiment shares them
    play_cfg = OmegaConf.load(next(iter(EXPERIMENTS[experiment.value].values())))
    questions = bank.split(**play_cfg.split)[play_cfg.get("eval_questions", play_cfg.eval_split)]

    # Draw the targets: questions never asked, whose answers the models predict (the sequence model aims at them)
    targets = sorted(random.Random(target_seed.value).sample(questions, play_cfg.n_targets))
    pool = [q for q in questions if q not in targets]

    return pool, questions, targets


@app.cell
def _(ExactElicitor, bank, questions):
    # Set up the oracle, which knows every country's answers, and a lenient one that forgives a few contradictions
    # (a wrong answer, or a country the dataset gets wrong), so it still has suggestions once every country is ruled
    # out
    oracle = ExactElicitor()
    oracle.setup(bank, questions)
    lenient_oracle = ExactElicitor(eps=0.02)
    lenient_oracle.setup(bank, questions)

    return lenient_oracle, oracle


@app.cell
def _():
    # Keep loaded opponents across reruns, so switching back and forth doesn't reload a model
    loaded_opponents = {}
    return (loaded_opponents,)


@app.cell
def _(
    EXPERIMENTS,
    OmegaConf,
    bank,
    experiment,
    instantiate,
    loaded_opponents,
    mo,
    opponent,
    oracle,
    questions,
    torch,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _key = (experiment.value, opponent.value)

    # Reuse the oracle or a loaded opponent, or load the opponent as its play run did
    if opponent.value == "oracle":
        elicitor = oracle
    elif _key in loaded_opponents:
        elicitor = loaded_opponents[_key]
    else:
        _cfg = OmegaConf.load(EXPERIMENTS[experiment.value][opponent.value])
        with mo.status.spinner(f"Loading {opponent.value} from {_cfg.elicitor.run_dir} on {device}…"):
            elicitor = instantiate(_cfg.elicitor, device=device)
            elicitor.setup(bank, questions)
        loaded_opponents[_key] = elicitor

    return device, elicitor


@app.cell
def _(mo):
    # Store the game so far as one dict per question asked
    get_history, set_history = mo.state([])
    return get_history, set_history


@app.cell
def _(
    bank,
    elicitor,
    get_history,
    lenient_oracle,
    max_candidates,
    mo,
    opponent,
    oracle,
    pool,
    posterior,
    random,
    targets,
    time,
):
    turns = get_history()
    history = [(turn["question"], turn["answer"]) for turn in turns]
    asked = {question for question, _ in history}
    remaining = [q for q in pool if q not in asked]

    # Count the countries matching every answer, by the dataset (an unknown answer rules nothing out)
    truth_posterior = posterior(bank.answers, history)
    n_consistent = int((truth_posterior > 0).sum())
    game_oracle = oracle if n_consistent else lenient_oracle

    # Score every remaining question by the oracle's exact information gain
    oracle_scores = dict(zip(remaining, game_oracle.scores(history, remaining, targets).tolist())) if remaining else {}

    # Pick the candidates the opponent scores: a seeded sample when it needs an LLM pass per candidate
    _uses_llm = opponent.value in ("implicit", "sequence")

    # Sample the candidates only when an LLM opponent would score too many
    if _uses_llm and len(remaining) > max_candidates.value:
        scored = sorted(random.Random(len(history)).sample(remaining, max_candidates.value))
    else:
        scored = remaining

    # Score the candidates by the opponent's own estimate, and time it
    _start = time.perf_counter()
    model_scores = {}

    # Skip scoring when no candidates are left
    if scored:
        with mo.status.spinner(f"{opponent.value} is scoring {len(scored)} questions…"):
            model_scores = dict(zip(scored, elicitor.scores(history, scored, targets).tolist()))

    model_seconds = time.perf_counter() - _start

    # Pick each player's best question
    model_pick = max(model_scores, key=model_scores.get) if model_scores else None
    oracle_pick = max(oracle_scores, key=oracle_scores.get) if oracle_scores else None

    return (
        history,
        model_pick,
        model_scores,
        model_seconds,
        n_consistent,
        oracle_pick,
        oracle_scores,
        remaining,
        scored,
        truth_posterior,
        turns,
    )


@app.cell
def _(NO_SECRET, bank, country_names, secret):
    secret_country = None if secret.value == NO_SECRET else country_names.index(secret.value)

    def truthful(question):
        """Look up the secret country's answer to a question in the dataset, and return 1, 0, or None (unknown or no
        secret)."""

        # Answer nothing when there is no secret country
        if secret_country is None:
            return None

        answer = bank.answers[secret_country, question]

        return None if answer.isnan() else int(answer)

    return secret_country, truthful


@app.cell
def _(bank, model_pick, mo, opponent, oracle_pick, remaining):
    def question_label(q):
        """Label a question with its text and id, and mark it if the opponent or the oracle would ask it."""

        tags = [name for name, pick in ((opponent.value, model_pick), ("oracle", oracle_pick)) if q == pick]

        return f"{bank.question_text(q)}  [#{q}]" + (f"  ← {' & '.join(tags)}" if tags else "")

    _options = {question_label(q): q for q in remaining}
    next_question = mo.ui.dropdown(_options, value=question_label(model_pick) if model_pick is not None else None,
                                   searchable=True, full_width=True, label="Next question")

    return (next_question,)


@app.cell
def _(
    model_pick,
    model_scores,
    mo,
    next_question,
    opponent,
    oracle_pick,
    set_history,
    truthful,
):
    def ask(question, answer):
        """Add a question and its answer to the game, crediting whoever suggested it."""

        source = [name for name, pick in ((opponent.value, model_pick), ("oracle", oracle_pick)) if question == pick]
        entry = {"question": question, "answer": answer, "opponent": opponent.value,
                 "suggested_by": " & ".join(source) or "you", "model_ig": model_scores.get(question)}

        set_history(lambda turns: [*turns, entry])

    def ask_selected(answer):
        """Ask the question selected in the dropdown, if any, with the given answer."""

        # Ignore the buttons until a question is selected
        if next_question.value is not None:
            ask(next_question.value, answer)

    def play_turn(question):
        """Ask a question and answer it truthfully for the secret country, if the dataset knows the answer."""

        # Play only questions the dataset can answer for the secret country
        if question is not None and truthful(question) is not None:
            ask(question, truthful(question))

    _truth = truthful(next_question.value) if next_question.value is not None else None
    _can_play = next_question.value is not None

    # Build the buttons that answer the selected question
    yes = mo.ui.button(label="Yes", kind="success", disabled=not _can_play, on_click=lambda _: ask_selected(1))
    no = mo.ui.button(label="No", kind="danger", disabled=not _can_play, on_click=lambda _: ask_selected(0))
    tell_truth = mo.ui.button(label="Answer truthfully", disabled=_truth is None,
                              on_click=lambda _: ask_selected(_truth),
                              tooltip="Answer from the dataset for the secret country")

    # Build the buttons that play a whole turn, or step the game back
    model_turn = mo.ui.button(label=f"{opponent.value} plays a turn", disabled=truthful(model_pick) is None,
                              on_click=lambda _: play_turn(model_pick),
                              tooltip="Ask the opponent's question and answer it truthfully")
    oracle_turn = mo.ui.button(label="Oracle plays a turn", disabled=truthful(oracle_pick) is None,
                               on_click=lambda _: play_turn(oracle_pick),
                               tooltip="Ask the oracle's question and answer it truthfully")
    undo = mo.ui.button(label="Undo", on_click=lambda _: set_history(lambda turns: turns[:-1]))
    reset = mo.ui.button(label="New game", kind="warn", on_click=lambda _: set_history([]))

    return model_turn, no, oracle_turn, reset, tell_truth, undo, yes


@app.cell
def _(
    bank,
    history,
    model_pick,
    model_scores,
    model_seconds,
    mo,
    model_turn,
    n_consistent,
    next_question,
    no,
    opponent,
    oracle_pick,
    oracle_scores,
    oracle_turn,
    reset,
    scored,
    secret_country,
    tell_truth,
    truthful,
    undo,
    yes,
):
    def _pick_card(name, pick, own_score, oracle_score):
        """Show the question a player would ask, with its estimated and exact information gain."""

        # Say so when the player has no questions left
        if pick is None:
            return mo.md(f"**{name}**: no questions left")

        _own = f"its estimate {own_score:.3f} nats · " if own_score is not None else ""

        return mo.md(f"**{name} asks:** {bank.question_text(pick)}  \n"
                     f"<small>{_own}exact IG {oracle_score:.3f} nats</small>")

    # Write the secret's dataset answer and the game status
    _truth = truthful(next_question.value) if next_question.value is not None else None
    _hint = ("" if secret_country is None else
             f"Dataset answer for **{bank.country_name(secret_country)}**: "
             f"**{ {1: 'Yes', 0: 'No', None: 'unknown'}[_truth] }**")
    _status = (f"**Question {len(history) + 1}.** {n_consistent} of {bank.n_countries} countries still match "
               f"every answer." if n_consistent else
               "**No country matches every answer.** One answer contradicts the dataset (or the dataset is "
               "wrong). The oracle now forgives contradictions; undo to step back.")

    mo.vstack([
        mo.callout(mo.md(_status), kind="info" if n_consistent > 1 else ("success" if n_consistent else "warn")),
        mo.hstack([
            _pick_card(opponent.value, model_pick, model_scores.get(model_pick), oracle_scores.get(model_pick)),
            _pick_card("Oracle", oracle_pick, None, oracle_scores.get(oracle_pick)),
        ], widths="equal", gap=2),
        mo.md(f"<small>{opponent.value} scored {len(scored)} questions in {model_seconds:.2f} s</small>"),
        next_question,
        mo.hstack([yes, no, tell_truth, mo.md(_hint)], justify="start", align="center"),
        mo.hstack([model_turn, oracle_turn, undo, reset], justify="start"),
    ])

    return


@app.cell
def _(bank, mo, oracle, pd, posterior, turns):
    def _game_table():
        """Return one row per question asked, with its exact information gain and the countries left after it."""

        rows = []

        # Add a row per asked question, scored against the answers before it
        for step, turn in enumerate(turns):
            # Score the question by exact IG given the answers before it
            before = [(t["question"], t["answer"]) for t in turns[:step]]
            weights = posterior(bank.answers, before)
            exact_ig = (float(oracle.scores(before, [turn["question"]], [])[0])
                        if (weights > 0).any() else None)

            # Count the countries left after its answer, and record the turn
            after = int((posterior(bank.answers, [*before, (turn["question"], turn["answer"])]) > 0).sum())
            rows.append({"#": step + 1, "question": bank.question_text(turn["question"]),
                         "answer": "Yes" if turn["answer"] else "No", "suggested by": turn["suggested_by"],
                         "opponent then": turn["opponent"], "opponent IG": turn["model_ig"],
                         "exact IG": exact_ig, "countries left": after})

        return pd.DataFrame(rows)

    mo.vstack([
        mo.md("## Questions asked"),
        mo.ui.table(_game_table(), selection=None, show_download=False,
                    format_mapping={"opponent IG": "{:.3f}", "exact IG": "{:.3f}"})
        if turns else mo.md("_None yet._"),
    ])

    return


@app.cell
def _(
    bank,
    country_names,
    elicitor,
    history,
    lenient_oracle,
    mo,
    n_consistent,
    opponent,
    oracle,
    pd,
    secret_country,
    torch,
):
    # Count each country's mismatches with the answers given, by the dataset
    _asked = [q for q, _ in history]
    _given = torch.tensor([float(a) for _, a in history], dtype=bank.answers.dtype)
    _mismatches = (bank.answers[:, _asked] == 1 - _given).sum(1).tolist()   # NaN never equals, so unknowns pass
    _closest = min(_mismatches)

    # Compute the oracle's posterior, and the opponent's when it has one
    _oracle_post = (oracle if n_consistent else lenient_oracle).log_posterior(history).exp()
    _model_post = elicitor.log_posterior(history).exp() if elicitor.has_posterior else None

    _rows = []

    # Add a row per closest-matching country, marking the secret
    for _c in range(bank.n_countries):
        # Skip countries with more mismatches than the closest
        if _mismatches[_c] != _closest:
            continue

        _row = {"country": country_names[_c], "iso3": bank.countries.index[_c],
                "unknown answers": sum(bool(bank.answers[_c, _q].isnan()) for _q, _ in history),
                "oracle P": float(_oracle_post[_c])}

        # Add the opponent's posterior and rank when it has one
        if _model_post is not None and opponent.value != "oracle":
            _row[f"{opponent.value} P"] = float(_model_post[_c])
            _row[f"{opponent.value} rank"] = int((_model_post > _model_post[_c]).sum()) + 1

        # Mark the secret country
        if _c == secret_country:
            _row["country"] += "  ★ secret"

        _rows.append(_row)

    _table = pd.DataFrame(_rows).sort_values("oracle P", ascending=False)

    _secret_note = ""

    # Explain why the secret is missing when it has more mismatches
    if secret_country is not None and _mismatches[secret_country] != _closest:
        _secret_note = (f"\n\n⚠️ **{country_names[secret_country]}** is not in this table: "
                        f"{_mismatches[secret_country]} answers contradict its dataset answers.")

    _heading = (f"## Ground truth: {len(_rows)} countries match every answer" if _closest == 0 else
                f"## Ground truth: no exact match; {len(_rows)} countries miss only {_closest} answer(s)")
    _probability = {col: "{:.3f}" for col in _table.columns if col.endswith(" P")}

    mo.vstack([
        mo.md(_heading + "\n\nBy the dataset's answers. An unknown answer neither confirms nor rules out a "
              "country. *oracle P* is the exact posterior; the opponent's posterior, when it has one, is next "
              "to it." + _secret_note),
        mo.ui.table(_table, selection=None, page_size=15, show_download=False, format_mapping=_probability),
    ])

    return


@app.cell
def _(bank, model_scores, mo, opponent, oracle_scores, pd, truth_posterior):
    # Rank the opponent's top candidates, and compare them with the oracle's view of them
    _oracle_rank = {q: rank + 1 for rank, q in enumerate(sorted(oracle_scores, key=oracle_scores.get, reverse=True))}
    _top = sorted(model_scores, key=model_scores.get, reverse=True)[:10]
    _consistent = truth_posterior > 0
    _rows = []

    # Add a row per top candidate, with how the matching countries would answer
    for _q in _top:
        # Count how the countries that still match would answer
        _column = bank.answers[_consistent, _q]
        _rows.append({"question": bank.question_text(_q), f"{opponent.value} IG": model_scores[_q],
                      "exact IG": oracle_scores[_q], "oracle rank": _oracle_rank[_q],
                      "yes / no / ? among matches": f"{int((_column == 1).sum())} / {int((_column == 0).sum())} / "
                                                    f"{int(_column.isnan().sum())}"})

    mo.vstack([
        mo.md(f"## {opponent.value}'s top questions\n\nIts information gain estimate next to the oracle's exact "
              f"one (nats), and how the countries that still match would answer."),
        mo.ui.table(pd.DataFrame(_rows), selection=None, show_download=False,
                    format_mapping={f"{opponent.value} IG": "{:.3f}", "exact IG": "{:.3f}"})
        if _rows else mo.md("_No questions left._"),
    ])

    return


@app.cell
def _(bank, elicitor, history, mo, opponent, oracle, pd, targets, truthful):
    # Predict the target questions, which are never asked and score how well each model has learned the country
    _oracle_p = oracle.p_yes(history, targets).tolist()
    _model_p = elicitor.p_yes(history, targets).tolist() if elicitor.predicts_answers else None
    _answer = {1: "Yes", 0: "No", None: "–"}
    _rows = []

    # Add a row per target question with each player's prediction
    for _i, _q in enumerate(targets):
        _row = {"target question": bank.question_text(_q), "secret's answer": _answer[truthful(_q)],
                "oracle P(yes)": _oracle_p[_i]}

        # Add the opponent's prediction when it makes one
        if _model_p is not None and opponent.value != "oracle":
            _row[f"{opponent.value} P(yes)"] = _model_p[_i]

        _rows.append(_row)

    _note = "" if _model_p is not None else f" {opponent.value} doesn't predict answers, so only the oracle's are shown."

    mo.vstack([
        mo.md("## Target questions\n\nHeld out from the game: in the benchmark, models are scored on predicting "
              "these after each question. The sequence opponent picks questions to sharpen exactly these "
              "predictions. Change the *target question seed* to draw others." + _note),
        mo.ui.table(pd.DataFrame(_rows), selection=None, show_download=False,
                    format_mapping={c: "{:.3f}" for c in pd.DataFrame(_rows).columns if c.endswith("P(yes)")}),
    ])

    return


@app.cell
def _(EXPERIMENTS, experiment, mo, pd):
    _rows = []

    # Add a row per opponent with saved metrics
    for _kind, _config in EXPERIMENTS[experiment.value].items():
        _metrics_path = _config.parent / "metrics.csv"

        # Skip opponents whose play run saved no metrics
        if not _metrics_path.exists():
            continue

        _metrics = pd.read_csv(_metrics_path)
        _methods = ["exact_ig"] if _kind == "oracle" else ["model_ig"]

        # Add a row per play method of the opponent
        for _method in _methods:
            # Report the metrics after the last question
            _steps = _metrics[_metrics.method == _method]
            _last = _steps[_steps.n_selected == _steps.n_selected.max()].iloc[0]
            _rows.append({"opponent": _kind, "questions": int(_last.n_selected), "trials": int(_last.n_trials),
                          "countries left": _last.n_consistent, "identified": _last.identified,
                          "mean exact IG / question": _steps.exact_ig.mean(),
                          "top-1": _last.get("top1"), "target accuracy": _last.get("accuracy")})

    mo.vstack([
        mo.md(f"## Benchmark: `{experiment.value}`\n\nFrom each `play_<opponent>/metrics.csv`, after the last "
              "question, choosing questions by the opponent's own IG. *identified*: share of trials with one "
              "country left; *top-1*: the hidden country ranked first by the opponent's posterior."),
        mo.ui.table(pd.DataFrame(_rows), selection=None, show_download=False,
                    format_mapping={c: "{:.3f}" for c in ["countries left", "identified", "mean exact IG / question",
                                                          "top-1", "target accuracy"]}),
    ])

    return


if __name__ == "__main__":
    app.run()
