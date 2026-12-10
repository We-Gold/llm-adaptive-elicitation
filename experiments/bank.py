import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from experiments.paths import ROOT
from experiments.settings import HOLDS_OUT_COUNTRIES, check_setting, setting_parts

SRC = ROOT / "data" / "processed_data" / "countries"
ANSWER_TEXT = {1: "Yes", 0: "No"}
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class CountryBank:
    """The countries question bank: every country's answer to every question, and the question text.

    answers[country, question] is 1 (yes), 0 (no) or NaN (unknown). Countries and questions are referred to
    by their row / column position everywhere else in the code.
    """

    countries: pd.DataFrame   # index iso3, column name
    questions: pd.DataFrame   # one row per question: id, question, group, ...
    answers: torch.Tensor     # [n_countries, n_questions] float64

    @classmethod
    def load(cls, src: Path = SRC) -> "CountryBank":
        """Load the bank from questions.csv and answers.csv in the processed dataset."""

        questions = pd.read_csv(src / "questions.csv")
        answer_table = pd.read_csv(src / "answers.csv", index_col="iso3")
        answers = torch.tensor(answer_table[questions["id"]].to_numpy(dtype=float), dtype=torch.float64)

        return cls(answer_table[["name"]], questions, answers)

    @property
    def n_countries(self) -> int:
        """Return the number of countries."""
        return self.answers.shape[0]

    @property
    def n_questions(self) -> int:
        """Return the number of questions."""
        return self.answers.shape[1]

    def question_text(self, question: int) -> str:
        """Return the wording of a question, as the models see it."""
        return self.questions.at[question, "question"]

    def country_name(self, country: int) -> str:
        """Return a country's name, as the models see it."""
        return self.countries["name"].iloc[country]

    def known_questions(self, country: int, questions) -> list[int]:
        """Return the questions whose answer is known for this country, keeping their order."""
        return [q for q in questions if not self.answers[country, q].isnan()]

    def split(self, unit="group", fractions=(0.7, 0.15, 0.15), seed=0,
              split_groups_over: int | None = None) -> dict[str, list[int]]:
        """Divide the questions into train, val and test, each a sorted list (see split_countries for countries).

        unit="group" keeps each feature group in one split, so a held-out threshold can't be read off a
        neighbouring one. Groups over split_groups_over questions (land_border, one question per neighbour) are
        split by question, so one draw can't fill the test set. unit="question" splits questions independently.
        unit="country" holds out countries instead, to test whether a model generalizes to new entities: training sees
        every question (for the training countries), and val and test ask the same questions as the group split's val
        and test, so the two splits are scored on the same questions.
        unit="countries_and_questions" holds out question groups (as "group") and countries (as split_countries) at
        once: training sees only training countries x training questions, and one model is scored in every setting
        (experiments/settings.py).
        """

        assert abs(sum(fractions) - 1) < 1e-9

        # Split the questions by group, since split_countries holds out the countries
        if unit == "countries_and_questions":
            return self.split("group", fractions, seed, split_groups_over)

        # Hold out countries only: train on every question, and score on the group split's val and test
        if unit == "country":
            by_group = self.split("group", fractions, seed, split_groups_over)
            return {"train": list(range(self.n_questions)), "val": by_group["val"], "test": by_group["test"]}

        units = self._split_units(unit, split_groups_over)

        # In random order, give each unit to the split furthest below its share of questions
        random.Random(seed).shuffle(units)
        splits = {name: [] for name in SPLIT_NAMES}

        # Give each unit to the split furthest below its share
        for questions in units:
            shortfall = {name: share * self.n_questions - len(splits[name])
                         for name, share in zip(SPLIT_NAMES, fractions)}
            splits[max(SPLIT_NAMES, key=shortfall.get)].extend(questions)

        return {name: sorted(questions) for name, questions in splits.items()}

    def split_countries(self, unit="group", fractions=(0.7, 0.15, 0.15), seed=0,
                        split_groups_over: int | None = None) -> dict[str, list[int]]:
        """Divide the countries into train, val and test for a unit that holds out countries, each a sorted list; any
        other unit holds out questions only, so every part gets every country."""

        assert abs(sum(fractions) - 1) < 1e-9
        countries = list(range(self.n_countries))

        # Give every part every country when the unit holds out questions only
        if unit not in HOLDS_OUT_COUNTRIES:
            return {name: countries for name in SPLIT_NAMES}

        # Shuffle the countries and cut them into the three parts by their shares
        random.Random(seed).shuffle(countries)
        n_train = round(fractions[0] * self.n_countries)
        n_val = round(fractions[1] * self.n_countries)
        parts = countries[:n_train], countries[n_train:n_train + n_val], countries[n_train + n_val:]

        return {name: sorted(part) for name, part in zip(SPLIT_NAMES, parts)}

    def eval_blocks(self, part: str, settings: list[str], unit="group", fractions=(0.7, 0.15, 0.15), seed=0,
                    split_groups_over: int | None = None) -> dict[str, tuple[list[int], list[int]]]:
        """Return the (countries, questions) a model is scored on in each setting, for part val or test."""

        split = self.split(unit, fractions, seed, split_groups_over)
        countries = self.split_countries(unit, fractions, seed, split_groups_over)
        blocks = {}

        # Pair each setting's countries with its questions
        for name in settings:
            check_setting(name, unit)
            countries_part, questions_part = setting_parts(name, part)
            blocks[name] = (countries[countries_part], split[questions_part])

        return blocks

    def _split_units(self, unit: str, split_groups_over: int | None) -> list[list[int]]:
        """Group the questions into units that must land in the same split, and return them."""

        # Treat each question as its own unit
        if unit == "question":
            return [[q] for q in range(self.n_questions)]

        # Reject units other than group and question
        if unit != "group":
            raise ValueError(f"unknown split unit {unit!r}; use 'group' or 'question'")

        units = []

        # Make a unit of each feature group, kept whole except the largest, whose questions split independently
        for _, members in self.questions.groupby("group", sort=True):
            members = list(members.index)

            # Split groups over split_groups_over questions into single questions
            if split_groups_over is not None and len(members) > split_groups_over:
                units.extend([q] for q in members)
            else:
                units.append(members)

        return units
