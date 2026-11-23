"""Turn the country feature table into a bank of yes/no questions.

Reads data/processed_data/countries/countries.csv and writes, to the same folder:
  questions.csv           one row per question: wording, rule, source, coverage
  answers.csv             one row per country, one column per question id:
                          1 = yes, 0 = no, blank = unknown (missing or unresolved conflicting data)
  question_conflicts.csv  cells where two sources disagree, with the
                          researched answer from answer_overrides.csv

The question families live in the questions/ package (see its docstring);
the generic machinery is in qbank. Questions range from broad splits ("Is it
in Europe?") to narrow ones (a shared land border with one country), since a
narrow question can be the most informative once few candidates are left.
Near-constant questions and copies of earlier ones are dropped.

Usage: uv run data/data_scripts/countries/build_questions.py
"""

import pandas as pd

from common import CURATED_DIR, PROCESSED_DIR
from qbank.bank import QuestionBank
from qbank.families import AgentScored
from questions import culture, economy, flags, geography, memberships, numeric, regions

FEATURES_CSV = "countries.csv"
AGENT_SOURCE = "CIA Factbook text, scored by LLM agent"

FAMILIES = [
    *numeric.FAMILIES,
    *regions.FAMILIES,
    *geography.FAMILIES,
    *culture.FAMILIES,
    *economy.FAMILIES,
    *flags.FAMILIES,
    *memberships.FAMILIES,
    AgentScored(CURATED_DIR / "agent_questions.csv", CURATED_DIR / "agent_answers.csv", AGENT_SOURCE),
]


def main() -> None:
    bank = QuestionBank(pd.read_csv(PROCESSED_DIR / FEATURES_CSV).set_index("iso3"))
    bank.generate(FAMILIES)
    bank.apply_answer_overrides(CURATED_DIR / "answer_overrides.csv")
    questions = bank.write(PROCESSED_DIR)
    print(questions.groupby("group").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
