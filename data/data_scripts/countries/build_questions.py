import pandas as pd

from common import CURATED_DIR, FEATURES_CSV, PROCESSED_DIR
from qbank.bank import QuestionBank
from qbank.families import AgentScored
from questions import culture, economy, flags, geography, memberships, numeric, regions

AGENT_SOURCE = "CIA Factbook text, scored by LLM agent"

# Generate the questions family by family, in this order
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
    """Turn the country feature table into a bank of yes/no questions and write it.

    Writes questions.csv (wording, rule, source and coverage per question),
    answers.csv (one row per country, one column per question: 1 yes, 0 no,
    blank unknown) and question_conflicts.csv (cells where sources disagree,
    with the researched answer from answer_overrides.csv). Questions range from
    broad splits ("Is it in Europe?") to narrow ones (a shared land border),
    since a narrow question can be the most informative once few candidates are
    left. Near-constant questions and copies of earlier ones are dropped.
    """

    # Generate every question, apply researched corrections and write the bank
    bank = QuestionBank(pd.read_csv(PROCESSED_DIR / FEATURES_CSV).set_index("iso3"))
    bank.generate(FAMILIES)
    bank.apply_answer_overrides(CURATED_DIR / "answer_overrides.csv")
    questions = bank.write(PROCESSED_DIR)

    # Print how many questions each group kept
    print(questions.groupby("group").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
