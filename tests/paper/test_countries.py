import pytest

from experiments.bank import ANSWER_TEXT, CountryBank
from experiments.paper.countries import entities, proportions


@pytest.fixture(scope="module")
def bank():
    """Load the country bank once for this module."""
    return CountryBank.load()


def parse(text):
    """Split an entity's text back into its Q/A pairs."""

    # Mirror TextDataClass.turn_text_into_tokens, whose str.strip removes characters, not a suffix
    return text.strip("<EOP>").split("<EOP>")[0].strip("<EOS>").split("<EOS>")


def test_unknowns_skipped_and_ids_line_up(bank):
    # Check every country's text against its bank answers
    for country, (text, qids) in enumerate(entities(bank)):
        # Check each known answer gives exactly one pair
        pairs = parse(text)
        assert len(pairs) == len(qids) == int((~bank.answers[country].isnan()).sum())

        # Check each pair's question and answer match its listed id
        for pair, qid in zip(pairs, qids):
            question, answer = pair.split("\n<Answer>")
            assert question == bank.question_text(qid)
            assert answer.strip() == ANSWER_TEXT[int(bank.answers[country, qid])]


def test_proportions(bank):
    shares = proportions(bank)
    assert len(shares) == bank.n_questions

    # Check each question's shares form a distribution over Yes and No
    for qid, answer_shares in shares.items():
        assert set(answer_shares) <= {"Yes", "No"}
        assert sum(answer_shares.values()) == pytest.approx(1)

        # Check the Yes share is the mean of the known answers
        column = bank.answers[:, qid]
        assert answer_shares.get("Yes", 0) == pytest.approx(float(column[~column.isnan()].mean()))
