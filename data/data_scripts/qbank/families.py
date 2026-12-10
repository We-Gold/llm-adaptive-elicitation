import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .bank import SEP, Question, QuestionBank, slug
from .grids import ABOVE, LOWER_TAIL, UPPER_TAIL, fmt_number, pick_thresholds

Column = str | Callable[[pd.DataFrame], pd.Series]

CHECK_GROUP = "check"  # agent questions in this group only measure agreement
CHECK_PREFIX = "check_"  # a check question measures agreement with the scripted question named without this prefix


def resolve(table: pd.DataFrame, column: Column) -> pd.Series:
    """Return a Column's values: the named column, or the result of calling the function on the table."""
    return table[column] if isinstance(column, str) else column(table)


def column_label(column: Column, column_name: str) -> str:
    """Name a Column for rule text: its own name, or `column_name` when it is a function."""
    return column if isinstance(column, str) else column_name


def known(series: pd.Series, test: Callable[[Any], Any]) -> pd.Series:
    """Apply a yes/no test to each value, keeping missing values missing (None)."""
    return series.map(lambda value: None if pd.isna(value) else test(value))


def contains(sets: pd.Series, value: Any) -> pd.Series:
    """Check whether each set holds `value`, returning None where the set is missing."""
    return sets.map(lambda values: None if values is None else value in values)


class QuestionFamily(ABC):
    """A generator of related questions: turns one feature (or a few) into questions for a QuestionBank.

    A dataset's question set is mostly a list of families configured with
    column names and wording; anything special gets its own subclass. Columns
    can be given as a column name, or as a function of the feature table (to
    combine sources or parse text). Missing values always give unknown answers,
    never "no", unless a family says otherwise.
    """

    @abstractmethod
    def add_to(self, bank: QuestionBank) -> None:
        """Generate this family's questions and add them to the bank."""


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
        """Add the question to the bank, with answers from its answer function."""
        bank.add(Question(id=self.id, text=self.text, group=self.group, source=self.source, rule=self.rule,
                          answers=self.answers(bank)))


@dataclass
class Keyword(QuestionFamily):
    """One question answered yes where a text column matches a regex (case-insensitive)."""

    id: str
    text: str
    group: str
    source: str
    column: Column
    pattern: str
    column_name: str = ""  # for the rule text when `column` is a function

    def add_to(self, bank: QuestionBank) -> None:
        """Add the question to the bank, answering yes where the text matches the pattern."""

        # Match the pattern in each text, leaving missing texts unknown
        texts = resolve(bank.table, self.column)
        answers = known(texts, lambda text: bool(re.search(self.pattern, text, re.I)))
        rule = f"{column_label(self.column, self.column_name)} matches /{self.pattern}/"

        bank.add(Question(id=self.id, text=self.text, group=self.group, source=self.source, rule=rule,
                          answers=answers))


@dataclass
class Thresholds(QuestionFamily):
    """ "More than x?" / "less than x?" questions at round numbers (see grids.pick_thresholds).

    `above` / `below` are templates with {x}, phrased so that "yes" is the
    smaller side. Leave `below` out (and pass lower=()) for upper-tail-only
    features. `step` is the rounding unit of the feature (years, children,
    percent); without one, thresholds are 1, 2, 3, 5 times a power of ten.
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
        """Pick round thresholds from the feature's values and add one question per threshold to the bank."""

        values = resolve(bank.table, self.column)
        thresholds = pick_thresholds(values, self.step, self.fixed, self.upper, self.lower)

        # Add one question per threshold, worded for its tail
        for threshold, side in thresholds.items():
            bank.add(self.question(values, threshold, side))

    def question(self, values: pd.Series, threshold: float, side: str) -> Question:
        """Build the "more than" (ABOVE) or "less than" (BELOW) question for one threshold."""

        # Build an id-safe name and the wording of the threshold
        sign = "minus_" if threshold < 0 else ""
        threshold_id = sign + slug(f"{abs(threshold):g}")  # -25 -> "minus_25", 0.5 -> "0_5"
        wording = self.fmt(threshold)

        # Ask "more than" for the upper tail and "less than" for the lower one
        if side == ABOVE:
            return Question(id=f"{self.id}_gt_{threshold_id}", text=self.above.format(x=wording), group=self.id,
                            source=self.source, rule=f"{self.id} > {threshold:g}",
                            answers=known(values, lambda v: v > threshold))

        return Question(id=f"{self.id}_lt_{threshold_id}", text=self.below.format(x=wording), group=self.id,
                        source=self.source, rule=f"{self.id} < {threshold:g}",
                        answers=known(values, lambda v: v < threshold))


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
        """Add one question per distinct value of the column to the bank."""

        values = resolve(bank.table, self.column)
        name = column_label(self.column, self.column_name)

        # Add one question per distinct value
        for category in sorted(values.dropna().unique()):
            answers = values.eq(category) if self.missing_means_no else known(values, lambda v: v == category)
            bank.add(Question(id=f"{self.id}_{slug(category)}",
                              text=self.text.format(v=self.labels.get(category, category)), group=self.id,
                              source=self.source, rule=f"{name} == {category!r}", answers=answers))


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
        """Add one question per value that at least min_count entities have to the bank."""

        # Turn each cell into its set of normalized values, and count how many entities have each
        sets = resolve(bank.table, self.column).map(self.normalized_set)
        counts = Counter(value for values in sets.dropna() for value in values)

        # Add one question per value that enough entities have
        name = column_label(self.column, self.column_name)
        note = f" ({self.rule_note})" if self.rule_note else ""

        # Add the question for each common enough value
        for value in sorted(value for value, count in counts.items() if count >= self.min_count):
            bank.add(Question(id=f"{self.id}_{slug(value)}", text=self.text.format(v=self.label(value)),
                              group=self.id, source=self.source, rule=f"{value!r} in {name}{note}",
                              answers=contains(sets, value)))

    def normalized_set(self, cell: Any) -> set[str] | None:
        """Split a cell into its normalized values, dropping those normalized to None (None for a missing cell)."""

        # Keep missing cells missing
        if pd.isna(cell):
            return None

        return {value for value in map(self.normalize, self.split(str(cell))) if value is not None}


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
        """Add the agent's questions to the bank, and report agreement for check questions instead of adding them."""

        # Add nothing until the agent has answered
        if not self.answers_csv.exists():
            return

        # Pivot the agent answers into an entities x questions grid
        spec = pd.read_csv(self.questions_csv)
        scored = pd.read_csv(self.answers_csv, dtype={"answer": "Int8"})
        grid = scored.pivot(index=bank.key, columns="question_id", values="answer").reindex(bank.table.index)

        # Sort each agent question into a calibration check or a regular question
        for question in spec.itertuples():
            answers = grid[question.id].astype("boolean")

            # Report agreement for calibration questions instead of adding them
            if question.group == CHECK_GROUP:
                report_agreement(bank, question.id, answers)
                continue

            # Add every other agent question as a regular question
            bank.add(Question(id=question.id, text=question.question, group=question.group, source=self.source,
                              rule=question.rule, answers=answers))


def report_agreement(bank: QuestionBank, check_id: str, answers: pd.Series) -> None:
    """Print how often an agent check question agrees with the scripted question it repeats."""

    # Compare the answers where both the agent and the scripted question know them
    scripted = bank.get(check_id.removeprefix(CHECK_PREFIX)).answers
    both = answers.notna() & scripted.notna()
    agree = int((answers == scripted)[both].sum())
    differ = list(answers.index[both & (answers != scripted)])

    print(f"agent check {check_id}: {agree}/{int(both.sum())} agree" + (f", differ: {differ}" if differ else ""))
