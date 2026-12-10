import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd

    return mo, np, pd


@app.cell
def _():
    YES, NO = "yes", "no"
    UNKNOWN_P_YES = 0.5  # P(yes) for a country whose answer is unknown
    PLAUSIBLE = 1e-4  # countries below this probability count as ruled out
    ENTROPY_CLIP = 1e-12  # keeps log2 finite at p = 0 or 1
    MAX_ERROR_RATE = 0.2  # largest ε on the slider
    EMPTY_SLOTS = 3  # question slots added after an example's steps
    TOP_QUESTIONS = 25  # follow-up questions shown
    CONFIDENT = 0.99  # the greedy player stops once one country is this likely...
    MAX_QUESTIONS = 25  # ...or after this many questions
    SEED = 0  # for the coin flips that answer unknown cells

    return (
        CONFIDENT,
        EMPTY_SLOTS,
        ENTROPY_CLIP,
        MAX_ERROR_RATE,
        MAX_QUESTIONS,
        NO,
        PLAUSIBLE,
        SEED,
        TOP_QUESTIONS,
        UNKNOWN_P_YES,
        YES,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # 20 Questions: countries and expected information gain

    Pick a few questions and answers. The notebook keeps a probability over the
    195 countries, shows which ones are still possible, and ranks follow-up
    questions by **expected information gain (EIG)**: how many bits, on
    average, the answer would tell us about the country.

    For a question $q$ and the current beliefs $w_c$ over countries $c$:

    $$
    \mathrm{EIG}(q) = H\Big(\sum_c w_c\, p_c\Big) - \sum_c w_c\, H(p_c),
    \qquad p_c = P(\text{yes} \mid c),\quad H(p) = -p\log_2 p - (1-p)\log_2(1-p)
    $$

    $p_c$ comes from the answer matrix: $1 - \varepsilon$ if the country's answer is yes,
    $\varepsilon$ if no, and $0.5$ if unknown. $\varepsilon$ is the chance an answer is wrong.
    With $\varepsilon = 0$ a single answer rules countries out for good.
    """)
    return


@app.cell
def _(mo, pd):
    # Load the question bank and answer matrix built by data/data_scripts/countries/build_questions.py.
    data_dir = mo.notebook_dir().parent / "data" / "processed_data" / "countries"
    questions = pd.read_csv(data_dir / "questions.csv").set_index("id")
    answers = pd.read_csv(data_dir / "answers.csv").set_index("iso3")
    names = answers.pop("name")
    answers = answers[questions.index]

    return answers, names, questions


@app.cell
def _(ENTROPY_CLIP, UNKNOWN_P_YES, answers, np):
    def binary_entropy(probability):
        """Compute H(p) in bits, clipping p so log2 stays finite at 0 and 1."""

        probability = np.clip(probability, ENTROPY_CLIP, 1 - ENTROPY_CLIP)
        return -(probability * np.log2(probability) + (1 - probability) * np.log2(1 - probability))


    def p_yes(error_rate):
        """Return P(answer is yes | country) for every country x question, given the answer error rate."""

        answer_matrix = answers.to_numpy(dtype=float)
        noisy = np.where(answer_matrix == 1, 1 - error_rate, error_rate)

        return np.where(np.isnan(answer_matrix), UNKNOWN_P_YES, noisy)


    def posterior(asked, error_rate):
        """Update uniform beliefs over countries with (question id, answered yes?) pairs, and return the normalized
        beliefs, or None if no country fits the answers."""

        p_yes_matrix = p_yes(error_rate)
        beliefs = np.ones(len(answers))

        # Weigh each country by how likely it was to give every answer so far
        for qid, yes in asked:
            column = p_yes_matrix[:, answers.columns.get_loc(qid)]
            beliefs = beliefs * (column if yes else 1 - column)

        return beliefs / beliefs.sum() if beliefs.sum() > 0 else None


    def eig(beliefs, error_rate):
        """Score every question by its expected information gain (bits) under the beliefs, and return the scores."""

        p_yes_matrix = p_yes(error_rate)

        return binary_entropy(beliefs @ p_yes_matrix) - beliefs @ binary_entropy(p_yes_matrix)

    return eig, posterior


@app.cell
def _(mo):
    mo.md("""
    ## Questions asked so far
    """)
    return


@app.cell
def _(MAX_ERROR_RATE, YES, mo):
    # List example games to start from, each as (question id, answer) steps.
    presets = {
        "Start from scratch": [],
        "African, landlocked": [("un_region_africa", YES), ("landlocked", YES)],
        "Big, Spanish-speaking": [("official_language_spanish", YES), ("population_gt_3e_07", YES)],
        "European, on the Mediterranean, in the EU": [
            ("un_region_europe", YES), ("coast_mediterranean", YES), ("member_eu", YES)],
        "Tropical, English-speaking, drives on the left": [
            ("climate_tropical", YES), ("official_language_english", YES), ("drives_left", YES)],
    }

    # Show the example picker and the error-rate slider
    preset = mo.ui.dropdown(list(presets), value="African, landlocked", label="Example")
    error_rate = mo.ui.slider(0, MAX_ERROR_RATE, step=0.01, value=0.0, label="Answer error rate ε", show_value=True)
    mo.hstack([preset, error_rate], justify="start", gap=2)

    return error_rate, preset, presets


@app.cell
def _(EMPTY_SLOTS, NO, YES, mo, preset, presets, questions):
    # Make one question / answer slot per example step, plus a few empty ones.
    question_options = dict(sorted(zip(questions.question, questions.index)))
    question_text = dict(zip(questions.index, questions.question))
    steps = presets[preset.value]
    n_slots = len(steps) + EMPTY_SLOTS

    # Fill the slots with the example's questions and answers
    pickers = mo.ui.array([
        mo.ui.dropdown(question_options, value=question_text[steps[i][0]] if i < len(steps) else None,
                       searchable=True, full_width=True)
        for i in range(n_slots)
    ])
    replies = mo.ui.array([
        mo.ui.radio([YES, NO], value=steps[i][1] if i < len(steps) else YES, inline=True)
        for i in range(n_slots)
    ])

    mo.vstack([mo.hstack([pickers[i], replies[i]], widths=[5, 1]) for i in range(n_slots)])

    return pickers, replies


@app.cell
def _(PLAUSIBLE, YES, error_rate, mo, names, np, pd, pickers, posterior, replies):
    # Update the beliefs with the chosen questions, and stop if no country fits.
    asked = [(qid, reply == YES) for qid, reply in zip(pickers.value, replies.value) if qid]
    beliefs = posterior(asked, error_rate.value)
    mo.stop(beliefs is None, mo.callout(mo.md("**No country matches these answers.** Try ε > 0."), kind="warn"))

    # List the countries that are still plausible, most likely first.
    possible = pd.DataFrame({"country": names.values, "probability": beliefs}, index=names.index)
    possible = possible[possible.probability > PLAUSIBLE].sort_values("probability", ascending=False)
    entropy = float(-(beliefs[beliefs > 0] * np.log2(beliefs[beliefs > 0])).sum())

    # Show summary numbers above the table
    mo.vstack([
        mo.hstack([
            mo.stat(len(possible), label="countries still possible"),
            mo.stat(f"{entropy:.2f} bits", label="uncertainty left",
                    caption=f"{2 ** entropy:.0f} equally likely countries"),
            mo.stat(len(asked), label="questions asked"),
        ], justify="start", gap=2),
        mo.ui.table(possible.assign(probability=possible.probability.round(4)), selection=None, page_size=10),
    ])

    return asked, beliefs


@app.cell
def _(mo):
    mo.md("""
    ## Best follow-up questions
    """)
    return


@app.cell
def _(PLAUSIBLE, TOP_QUESTIONS, UNKNOWN_P_YES, answers, asked, eig, error_rate, mo, pd, questions, beliefs):
    # Score every question not asked yet by its EIG.
    gains = pd.Series(eig(beliefs, error_rate.value), index=questions.index).drop([qid for qid, _ in asked])

    # Count how each question splits the plausible countries.
    split = answers[beliefs > PLAUSIBLE]
    ranked = pd.DataFrame({
        "question": questions.question,
        "group": questions.group,
        "EIG (bits)": gains.round(3),
        "P(yes)": pd.Series(beliefs @ answers.fillna(UNKNOWN_P_YES).to_numpy(), index=questions.index).round(3),
        "yes": split.eq(1).sum(),
        "no": split.eq(0).sum(),
        "unknown": split.isna().sum(),
    }).loc[gains.index].sort_values("EIG (bits)", ascending=False)

    # Show the top questions under a short explanation
    mo.vstack([
        mo.md("The most informative question splits the plausible countries closest to 50/50. "
              "Once few countries remain, narrow questions (a single border, a specific language) "
              "often rise to the top."),
        mo.ui.table(ranked.head(TOP_QUESTIONS), selection=None, page_size=10),
    ])

    return


@app.cell
def _(CONFIDENT, mo):
    mo.md(f"""
    ## Watch a greedy player

    The player always asks the question with the highest EIG and stops once one country has
    at least {CONFIDENT:.0%} probability. Unknown cells are answered with a coin flip, as a person
    without that information might.
    """)
    return


@app.cell
def _(mo, names):
    secret = mo.ui.dropdown(dict(sorted(zip(names.values, names.index))), value="Japan",
                            label="Secret country", searchable=True)
    secret

    return (secret,)


@app.cell
def _(
    CONFIDENT,
    MAX_QUESTIONS,
    NO,
    PLAUSIBLE,
    SEED,
    YES,
    answers,
    eig,
    error_rate,
    mo,
    names,
    np,
    pd,
    posterior,
    questions,
    secret,
):
    def play(target: str, error_rate: float) -> pd.DataFrame:
        """Play a greedy max-EIG game against `target`, and return one row per question asked."""

        rng = np.random.default_rng(SEED)
        asked, rows = [], []
        beliefs = posterior(asked, error_rate)

        # Ask questions until one country is likely enough or the question budget runs out
        while beliefs.max() < CONFIDENT and len(asked) < MAX_QUESTIONS:
            # Ask the most informative question left.
            gains = pd.Series(eig(beliefs, error_rate), index=questions.index).drop([qid for qid, _ in asked])
            qid = gains.idxmax()

            # Answer it truthfully, or with a coin flip if the data has no answer.
            truth = answers.at[target, qid]
            yes = bool(rng.random() < 0.5) if pd.isna(truth) else bool(truth)
            asked.append((qid, yes))
            beliefs = posterior(asked, error_rate)

            # Record the step for the table
            rows.append({
                "question": questions.at[qid, "question"],
                "answer": YES if yes else NO,
                "EIG (bits)": round(gains[qid], 3),
                "countries left": int((beliefs > PLAUSIBLE).sum()),
                "top guess": f"{names.iloc[beliefs.argmax()]} ({beliefs.max():.0%})",
            })

        return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="step"))


    game = play(secret.value, error_rate.value)
    mo.ui.table(game, selection=None, page_size=MAX_QUESTIONS)

    return


if __name__ == "__main__":
    app.run()
