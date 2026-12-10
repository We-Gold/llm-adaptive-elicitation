import json
import random

import pandas as pd

from experiments.bank import ANSWER_TEXT, SRC, CountryBank

OUT = SRC / "elicit"


def entities(bank: CountryBank) -> list[tuple[str, list[int]]]:
    """Write each country's known Q/A pairs as marked-up text, and return (text, question ids) per country.

    Unknown answers are left out, so a pair's position in the text isn't its question id.
    """

    out = []

    # Build one entity per country
    for country in range(bank.n_countries):
        # Join the known Q/A pairs into one marked-up entity
        known = bank.known_questions(country, range(bank.n_questions))
        text = "".join(f"{bank.question_text(q)}\n<Answer>{ANSWER_TEXT[int(bank.answers[country, q])]}\n<EOS>"
                       for q in known)
        out.append((text + "<EOP>", known))

    return out


def proportions(bank: CountryBank) -> dict[int, dict[str, float]]:
    """Compute the share of countries giving each answer, keyed by question id rather than position."""

    shares = {}

    # Count each question's answer shares
    for question in range(bank.n_questions):
        answers = pd.Series(bank.answers[:, question].numpy()).dropna().astype(int).map(ANSWER_TEXT)
        shares[question] = answers.value_counts(normalize=True).to_dict()

    return shares


def to_split(parts: dict[str, list[int]], country_entities: list[tuple[str, list[int]]],
             answer_shares: dict[int, dict[str, float]]) -> dict:
    """Assemble and return the data dict for one assignment of countries to splits, with question ids and answer
    shares."""

    # Join each split's entity texts and list their question ids
    data = {name: "".join(country_entities[i][0] for i in members) for name, members in parts.items()}
    data["qids"] = {name: [country_entities[i][1] for i in members] for name, members in parts.items()}
    data["proportion_dict"] = answer_shares

    return data


def build(seed=0) -> None:
    """Write the countries as Q/A text, for the baseline models and the trial-based eval.

    all_entities.json puts every country in "test" (to score a model trained elsewhere); split_entities.json
    splits countries 70/15/15 (to fine-tune a baseline model on countries).
    """

    bank = CountryBank.load()
    country_entities, answer_shares = entities(bank), proportions(bank)

    # Split countries at random, so held-out countries are unseen entities
    order = list(range(len(country_entities)))
    random.Random(seed).shuffle(order)
    train_end, val_end = int(0.7 * len(order)), int(0.85 * len(order))
    splits = {
        "all_entities.json": {"train": [], "val": [], "test": list(range(len(country_entities)))},
        "split_entities.json": {"train": order[:train_end], "val": order[train_end:val_end],
                                "test": order[val_end:]},
    }

    OUT.mkdir(parents=True, exist_ok=True)

    # Write each split assignment to its own file
    for name, parts in splits.items():
        with open(OUT / name, "w") as f:
            json.dump(to_split(parts, country_entities, answer_shares), f)

    print(f"{len(country_entities)} countries, {bank.n_questions} questions -> {OUT}")


if __name__ == "__main__":
    build()
