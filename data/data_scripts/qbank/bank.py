"""Questions, and the bank that generates, corrects, filters and writes them."""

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
    id: str
    text: str
    group: str
    source: str
    rule: str
    answers: pd.Series  # nullable boolean indexed by entity key; <NA> = unknown


class QuestionBank:
    """Yes/no questions over a feature table (indexed by the entity key)."""

    def __init__(self, table: pd.DataFrame, name_column: str = "name", min_yes: int = MIN_YES):
        self.table = table
        self.name_column = name_column
        self.min_yes = min_yes
        self.questions: list[Question] = []
        self.conflicts: list[dict] = []  # cells where sources disagree
        self.overrides = pd.DataFrame(columns=[self.key, *OVERRIDE_COLUMNS])

    @property
    def key(self) -> str:
        return self.table.index.name

    def add(self, id, text, group, source, rule, answers) -> None:
        answers = pd.Series(answers, index=self.table.index, dtype="boolean")
        self.questions.append(Question(id, text, group, source, rule, answers))

    def get(self, id: str) -> Question:
        return next(q for q in self.questions if q.id == id)

    def sets(self, column: str) -> pd.Series:
        """A "; "-joined column as sets of values (None where the column is missing)."""
        return self.table[column].map(lambda x: None if pd.isna(x) else set(str(x).split(SEP)))

    def generate(self, families: list["QuestionFamily"]) -> None:
        for family in families:
            family.add_to(self)
        ids = [q.id for q in self.questions]
        assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})

    def merge(self, id: str, by_source: dict[str, pd.Series]) -> pd.Series:
        """Combine several sources' answers to one question.

        A cell takes the answer the known sources agree on; if they disagree
        it is left unknown and logged in self.conflicts.
        """
        answers = pd.Series(None, index=self.table.index, dtype="boolean")
        for entity in answers.index:
            known = {name: s[entity] for name, s in by_source.items() if not pd.isna(s[entity])}
            if len(set(known.values())) == 1:
                answers[entity] = next(iter(known.values()))
            elif known:
                self.conflicts.append({"question_id": id, self.key: entity,
                                       "name": self.table.at[entity, self.name_column],
                                       **{name: int(v) for name, v in known.items()}})
        return answers

    def apply_answer_overrides(self, overrides_csv: Path) -> None:
        """Set cells listed in an overrides CSV (<key>, question_id, answer, reason, source_url).

        Fails loudly on a typo in the question id or entity.
        """
        if not overrides_csv.exists():
            return
        self.overrides = pd.read_csv(overrides_csv, dtype={"answer": "Int8"})[[self.key, *OVERRIDE_COLUMNS]]
        ids = {q.id for q in self.questions}
        for o in self.overrides.to_dict("records"):
            if o["question_id"] not in ids or o[self.key] not in self.table.index:
                raise KeyError(f"answer override for unknown question/{self.key}: {o[self.key]} {o['question_id']}")
            self.get(o["question_id"]).answers[o[self.key]] = None if pd.isna(o["answer"]) else bool(o["answer"])

    def kept(self) -> list[Question]:
        """Questions worth asking: not near-constant and not a copy or mirror of an earlier one."""
        kept, seen = [], set()
        for q in self.questions:
            # Too few yes or no answers to be useful.
            known = q.answers.dropna()
            if known.sum() < self.min_yes or (~known).sum() < self.min_yes:
                continue

            # Same answers as an earlier question, or exactly the opposite ones.
            key = tuple(q.answers.astype("Int8").fillna(UNKNOWN))
            mirror = tuple(UNKNOWN if v == UNKNOWN else 1 - v for v in key)
            if key in seen or mirror in seen:
                continue

            seen.add(key)
            kept.append(q)
        return kept

    def write(self, out_dir: Path) -> pd.DataFrame:
        """Write the answer matrix, question list and conflicts; returns the question list."""
        kept = self.kept()
        out_dir.mkdir(parents=True, exist_ok=True)

        # Answer matrix: entities x questions; 1 yes, 0 no, blank unknown.
        answers = pd.DataFrame({q.id: q.answers.astype("Int8") for q in kept})
        answers.insert(0, self.name_column, self.table[self.name_column])
        answers.to_csv(out_dir / ANSWERS_CSV)

        # Question list with coverage counts.
        questions = pd.DataFrame([{
            "id": q.id, "question": q.text, "group": q.group, "source": q.source, "rule": q.rule,
            "n_yes": int(q.answers.sum()), "n_no": int((~q.answers.dropna()).sum()),
            "n_unknown": int(q.answers.isna().sum()),
        } for q in kept])
        questions["yes_share"] = (questions.n_yes / (questions.n_yes + questions.n_no)).round(3)
        questions.to_csv(out_dir / QUESTIONS_CSV, index=False)

        # Source disagreements, with the researched answer where there is one.
        columns = list(dict.fromkeys(["question_id", self.key, "name", *(k for c in self.conflicts for k in c)]))
        conflicts = pd.DataFrame(self.conflicts, columns=columns)
        resolved = self.overrides[["question_id", self.key, "answer", "reason"]]
        conflicts.merge(resolved, on=["question_id", self.key], how="left").to_csv(
            out_dir / CONFLICTS_CSV, index=False)

        print(f"{len(self.questions)} candidate questions -> {len(kept)} kept, "
              f"{len(self.conflicts)} conflicting cells")
        return questions


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
