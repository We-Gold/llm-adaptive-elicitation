"""Generic question families.

A family turns one feature (or a few) into questions and adds them to a
QuestionBank. A dataset's question set is mostly a list of these, configured
with column names and wording; anything special gets its own subclass.

Columns can be given as a column name, or as a function of the feature table
(to combine sources or parse text). Missing values always give unknown
answers, never "no", unless a family says otherwise.
"""

import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .bank import SEP, QuestionBank, slug
from .grids import ABOVE, LOWER_TAIL, UPPER_TAIL, fmt_number, pick_thresholds

Column = str | Callable[[pd.DataFrame], pd.Series]

CHECK_GROUP = "check"  # agent questions in this group only measure agreement
CHECK_PREFIX = "check_"  # ...with the scripted question named without the prefix


def resolve(table: pd.DataFrame, column: Column) -> pd.Series:
    return table[column] if isinstance(column, str) else column(table)


def known(series: pd.Series, test) -> pd.Series:
    """Apply a yes/no test to each value, keeping missing values missing."""
    return series.map(lambda v: None if pd.isna(v) else test(v))


def contains(sets: pd.Series, value) -> pd.Series:
    """Whether each set holds `value` (None where the set is missing)."""
    return sets.map(lambda s: None if s is None else value in s)


class QuestionFamily(ABC):
    @abstractmethod
    def add_to(self, bank: QuestionBank) -> None:
        """Add this family's questions to the bank."""


@dataclass
class Single(QuestionFamily):
    """One question with a custom answer function of the bank."""

    id: str
    text: str
    group: str
    source: str
    rule: str
    answers: Callable[[QuestionBank], pd.Series]

    def add_to(self, bank: QuestionBank) -> None:
        bank.add(self.id, self.text, self.group, self.source, self.rule, self.answers(bank))


@dataclass
class Keyword(QuestionFamily):
    """Yes if a text column matches a regex (case-insensitive)."""

    id: str
    text: str
    group: str
    source: str
    column: Column
    pattern: str
    column_name: str = ""  # for the rule text when `column` is a function

    def add_to(self, bank: QuestionBank) -> None:
        texts = resolve(bank.table, self.column)
        name = self.column if isinstance(self.column, str) else self.column_name
        bank.add(self.id, self.text, self.group, self.source, f"{name} matches /{self.pattern}/",
                 known(texts, lambda t: bool(re.search(self.pattern, t, re.I))))


@dataclass
class Thresholds(QuestionFamily):
    """ "More than x?" / "less than x?" questions at round numbers (see grids.pick_thresholds).

    `above` / `below` are templates with {x}, phrased so that "yes" is the
    smaller side. Leave `below` out (and pass lower=()) for upper-tail-only
    features.
    """

    id: str
    column: Column
    source: str
    above: str
    below: str | None = None
    step: float | None = None
    fmt: Callable[[float], str] = fmt_number
    fixed: tuple = ()
    upper: tuple = UPPER_TAIL
    lower: tuple = LOWER_TAIL

    def add_to(self, bank: QuestionBank) -> None:
        values = resolve(bank.table, self.column)
        thresholds = pick_thresholds(values, self.step, self.fixed, self.upper, self.lower)

        # One question per threshold, worded for its tail.
        for x, side in thresholds.items():
            x_id = ("minus_" if x < 0 else "") + slug(f"{abs(x):g}")  # -25 -> "minus_25", 0.5 -> "0_5"
            if side == ABOVE:
                bank.add(f"{self.id}_gt_{x_id}", self.above.format(x=self.fmt(x)), self.id,
                         self.source, f"{self.id} > {x:g}", known(values, lambda v: v > x))
            else:
                bank.add(f"{self.id}_lt_{x_id}", self.below.format(x=self.fmt(x)), self.id,
                         self.source, f"{self.id} < {x:g}", known(values, lambda v: v < x))


@dataclass
class Categories(QuestionFamily):
    """One question per value of a single-valued column ("Is it in {v}?")."""

    id: str
    column: Column
    source: str
    text: str  # template with {v}
    labels: dict[str, str] = field(default_factory=dict)  # value -> wording, where they differ
    missing_means_no: bool = False  # e.g. sub-regions that only some entities have
    column_name: str = ""  # for the rule text when `column` is a function

    def add_to(self, bank: QuestionBank) -> None:
        values = resolve(bank.table, self.column)
        name = self.column if isinstance(self.column, str) else self.column_name
        for value in sorted(values.dropna().unique()):
            answers = values.eq(value) if self.missing_means_no else known(values, lambda v: v == value)
            bank.add(f"{self.id}_{slug(value)}", self.text.format(v=self.labels.get(value, value)), self.id,
                     self.source, f"{name} == {value!r}", answers)


@dataclass
class SetMembership(QuestionFamily):
    """One question per value of a multi-valued ("; "-joined) column ("Is {v} an official language?").

    `normalize` maps raw values to the value asked about (None drops it), so
    shades can be grouped into colours or dialects into languages.
    `split` turns a cell into its raw values, for lists not joined with "; "
    (the Factbook's comma-separated lists). `min_count` skips values that
    fewer entities have.
    """

    id: str
    column: Column
    source: str
    text: str  # template with {v}
    label: Callable[[str], str] = str  # value -> wording
    normalize: Callable[[str], str | None] = str
    rule_note: str = ""  # appended to the rule, e.g. how values were normalized
    split: Callable[[str], list[str]] = lambda cell: cell.split(SEP)
    min_count: int = 0
    column_name: str = ""  # for the rule text when `column` is a function

    def add_to(self, bank: QuestionBank) -> None:
        cells = resolve(bank.table, self.column)
        sets = cells.map(lambda c: None if pd.isna(c) else
                         {v for v in map(self.normalize, self.split(str(c))) if v is not None})
        counts = Counter(v for s in sets.dropna() for v in s)
        name = self.column if isinstance(self.column, str) else self.column_name
        note = f" ({self.rule_note})" if self.rule_note else ""
        for value in sorted(v for v, n in counts.items() if n >= self.min_count):
            bank.add(f"{self.id}_{slug(value)}", self.text.format(v=self.label(value)), self.id, self.source,
                     f"{value!r} in {name}{note}", contains(sets, value))


@dataclass
class AgentScored(QuestionFamily):
    """Questions answered by an LLM agent, read from two CSVs.

    questions_csv: id, question, group, columns, rule (the instructions the agent followed)
    answers_csv:   <key>, question_id, answer (1 / 0 / blank), evidence
    Questions in CHECK_GROUP repeat a scripted question and only report how
    often the agent agrees with it.
    """

    questions_csv: Path
    answers_csv: Path
    source: str

    def add_to(self, bank: QuestionBank) -> None:
        if not self.answers_csv.exists():
            return

        # Agent answers as an entities x questions grid.
        spec = pd.read_csv(self.questions_csv)
        scored = pd.read_csv(self.answers_csv, dtype={"answer": "Int8"})
        grid = scored.pivot(index=bank.key, columns="question_id", values="answer").reindex(bank.table.index)

        for r in spec.itertuples():
            answers = grid[r.id].astype("boolean")

            # Calibration questions: report agreement with the scripted answers.
            if r.group == CHECK_GROUP:
                scripted = bank.get(r.id.removeprefix(CHECK_PREFIX)).answers
                both = answers.notna() & scripted.notna()
                differ = list(answers.index[both & (answers != scripted)])
                print(f"agent check {r.id}: {int((answers == scripted)[both].sum())}/{int(both.sum())} agree"
                      + (f", differ: {differ}" if differ else ""))
                continue

            # Everything else becomes a regular question.
            bank.add(r.id, r.question, r.group, self.source, r.rule, answers)
