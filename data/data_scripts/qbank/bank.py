import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .families import QuestionFamily

SEP = "; "  # separator of multi-valued columns in feature tables
MIN_YES = 2  # a question needs at least this many yes (and no) answers
UNKNOWN = -1  # stands in for a missing answer when comparing answer vectors

QUESTIONS_CSV = "questions.csv"
ANSWERS_CSV = "answers.csv"
CONFLICTS_CSV = "question_conflicts.csv"
OVERRIDE_COLUMNS = ["question_id", "answer", "reason", "source_url"]


@dataclass
class Question:
    """One yes/no question with its answer for every entity."""

    id: str
    text: str
    group: str
    source: str
    rule: str
    answers: pd.Series  # nullable boolean indexed by entity key; <NA> = unknown


class QuestionBank:
    """Yes/no questions over a feature table (indexed by the entity key).

    The bank runs a list of QuestionFamilies over the table, applies per-answer
    corrections, drops useless questions and writes the question list and
    answer matrix.
    """

    def __init__(self, table: pd.DataFrame, name_column: str = "name", min_yes: int = MIN_YES):
        """Start an empty bank over the feature table: no questions, conflicts or answer overrides yet."""

        self.table = table
        self.name_column = name_column
        self.min_yes = min_yes
        self.questions: list[Question] = []
        self.conflicts: list[dict] = []  # cells where sources disagree
        self.overrides = pd.DataFrame(columns=[self.key, *OVERRIDE_COLUMNS])

    @property
    def key(self) -> str:
        """Return the entity key column, i.e. the feature table's index name."""
        return self.table.index.name

    def add(self, question: Question) -> None:
        """Append a question to the bank, aligning its answers to the entities as nullable booleans."""

        question.answers = pd.Series(question.answers, index=self.table.index, dtype="boolean")
        self.questions.append(question)

    def get(self, question_id: str) -> Question:
        """Look up a question in the bank by its id."""
        return next(question for question in self.questions if question.id == question_id)

    def sets(self, column: str) -> pd.Series:
        """Split a "; "-joined column into sets of values, so families can test membership (None where missing)."""
        return self.table[column].map(lambda cell: None if pd.isna(cell) else set(str(cell).split(SEP)))

    def generate(self, families: list["QuestionFamily"]) -> None:
        """Add every family's questions to the bank, failing if two questions share an id."""

        # Let each family add its questions
        for family in families:
            family.add_to(self)

        # Fail loudly on duplicate question ids, listing them
        ids = [question.id for question in self.questions]
        duplicates = sorted({question_id for question_id in ids if ids.count(question_id) > 1})
        assert len(ids) == len(set(ids)), duplicates

    def merge(self, question_id: str, by_source: dict[str, pd.Series]) -> pd.Series:
        """Combine several sources' answers to one question and return the merged answers.

        A cell takes the answer the known sources agree on; if they disagree
        it is left unknown and logged in self.conflicts.
        """

        answers = pd.Series(None, index=self.table.index, dtype="boolean")

        # Merge the sources' answers entity by entity
        for entity in answers.index:
            known = {name: source_answers[entity] for name, source_answers in by_source.items()
                     if not pd.isna(source_answers[entity])}

            # Take the answer the sources agree on, or log their disagreement as a conflict
            if len(set(known.values())) == 1:
                answers[entity] = next(iter(known.values()))
            elif known:
                self.conflicts.append({"question_id": question_id, self.key: entity,
                                       "name": self.table.at[entity, self.name_column],
                                       **{name: int(answer) for name, answer in known.items()}})

        return answers

    def apply_answer_overrides(self, overrides_csv: Path) -> None:
        """Overwrite the answers listed in an overrides CSV (<key>, question_id, answer, reason, source_url).

        Does nothing if the file is missing, and fails loudly on a typo in the
        question id or entity.
        """

        # Keep the generated answers when there is no overrides file
        if not overrides_csv.exists():
            return

        self.overrides = pd.read_csv(overrides_csv, dtype={"answer": "Int8"})[[self.key, *OVERRIDE_COLUMNS]]

        # Overwrite each listed answer, treating a blank answer as unknown
        ids = {question.id for question in self.questions}

        # Apply each override to its question's answers
        for override in self.overrides.to_dict("records"):
            entity, question_id, answer = override[self.key], override["question_id"], override["answer"]

            # Fail loudly on a typo in the question id or entity
            if question_id not in ids or entity not in self.table.index:
                raise KeyError(f"answer override for unknown question/{self.key}: {entity} {question_id}")

            self.get(question_id).answers[entity] = None if pd.isna(answer) else bool(answer)

    def kept(self) -> list[Question]:
        """Select the questions worth asking: not near-constant and not a copy or mirror of an earlier one."""

        kept, seen = [], set()

        # Keep each question that is informative and new
        for question in self.questions:
            # Skip questions with too few yes or no answers to be useful
            known = question.answers.dropna()

            # Skip near-constant questions
            if known.sum() < self.min_yes or (~known).sum() < self.min_yes:
                continue

            # Skip questions with the same answers as an earlier one, or exactly the opposite ones
            signature = tuple(question.answers.astype("Int8").fillna(UNKNOWN))
            mirror = tuple(UNKNOWN if answer == UNKNOWN else 1 - answer for answer in signature)

            # Skip copies and mirrors of a kept question
            if signature in seen or mirror in seen:
                continue

            seen.add(signature)
            kept.append(question)

        return kept

    def write(self, out_dir: Path) -> pd.DataFrame:
        """Write the answer matrix, question list and conflicts CSVs to out_dir, and return the question list."""

        kept = self.kept()
        out_dir.mkdir(parents=True, exist_ok=True)

        # Write the answer matrix: entities x questions; 1 yes, 0 no, blank unknown
        answers = pd.DataFrame({question.id: question.answers.astype("Int8") for question in kept})
        answers.insert(0, self.name_column, self.table[self.name_column])
        answers.to_csv(out_dir / ANSWERS_CSV)

        # Write the question list with coverage counts
        questions = pd.DataFrame([question_row(question) for question in kept])
        questions["yes_share"] = (questions.n_yes / (questions.n_yes + questions.n_no)).round(3)
        questions.to_csv(out_dir / QUESTIONS_CSV, index=False)

        # Write the source disagreements, with the researched answer where there is one
        columns = list(dict.fromkeys(["question_id", self.key, "name",
                                      *(column for conflict in self.conflicts for column in conflict)]))
        conflicts = pd.DataFrame(self.conflicts, columns=columns)
        resolved = self.overrides[["question_id", self.key, "answer", "reason"]]
        conflicts = conflicts.merge(resolved, on=["question_id", self.key], how="left")
        conflicts.to_csv(out_dir / CONFLICTS_CSV, index=False)


        # Report how many candidates survived and how many cells conflict
        print(f"{len(self.questions)} candidate questions -> {len(kept)} kept, "
              f"{len(self.conflicts)} conflicting cells")

        return questions


def question_row(question: Question) -> dict:
    """Describe a question as one row of questions.csv: wording, provenance and answer counts."""
    return {
        "id": question.id, "question": question.text, "group": question.group,
        "source": question.source, "rule": question.rule,
        "n_yes": int(question.answers.sum()), "n_no": int((~question.answers.dropna()).sum()),
        "n_unknown": int(question.answers.isna().sum()),
    }


def slug(text: str) -> str:
    """Turn text into an id-safe slug: lowercase, with runs of other characters replaced by "_"."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
