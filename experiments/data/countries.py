"""Countries dataset -> the authors' text format, so their model and evaluation code run on it unchanged.

Writes two files to data/processed_data/countries/elicit/:
  all_entities.json    every country under "test", for scoring a model trained elsewhere
  split_entities.json  70/15/15 train/val/test by country, as in the paper, for fine-tuning on countries
"""
import json
import random

import pandas as pd

from experiments.paths import ROOT

SRC = ROOT / "data" / "processed_data" / "countries"
OUT = SRC / "elicit"
ANSWERS = {1: "Yes", 0: "No"}


def entities(questions, answers):
    """One (text, question ids) per country. Unknown answers are left out, so positions differ from ids."""
    out = []
    for _, row in answers.iterrows():
        text, qids = "", []
        for qid, (col, question) in enumerate(questions.items()):
            if pd.notna(row[col]):
                text += f"{question}\n<Answer>{ANSWERS[int(row[col])]}\n<EOS>"
                qids.append(qid)
        out.append((text + "<EOP>", qids))
    return out


def proportions(questions, answers):
    # keyed by question id, unlike upstream's make_proportion_dict which keys by position
    out = {}
    for qid, col in enumerate(questions.index):
        counts = answers[col].dropna().astype(int).map(ANSWERS).value_counts(normalize=True)
        out[qid] = counts.to_dict()
    return out


def to_split(parts, ents, props):
    data = {name: "".join(ents[i][0] for i in idx) for name, idx in parts.items()}
    data["qids"] = {name: [ents[i][1] for i in idx] for name, idx in parts.items()}
    data["proportion_dict"] = props
    return data


def build(seed=0):
    questions = pd.read_csv(SRC / "questions.csv", index_col="id")["question"]
    answers = pd.read_csv(SRC / "answers.csv", index_col="iso3").drop(columns="name")[questions.index]
    ents, props = entities(questions, answers), proportions(questions, answers)

    order = list(range(len(ents)))
    random.Random(seed).shuffle(order)
    a, b = int(0.7 * len(order)), int(0.85 * len(order))
    splits = {
        "all_entities.json": {"train": [], "val": [], "test": list(range(len(ents)))},
        "split_entities.json": {"train": order[:a], "val": order[a:b], "test": order[b:]},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, parts in splits.items():
        with open(OUT / name, "w") as f:
            json.dump(to_split(parts, ents, props), f)
    print(f"{len(ents)} countries, {len(questions)} questions -> {OUT}")


if __name__ == "__main__":
    build()
