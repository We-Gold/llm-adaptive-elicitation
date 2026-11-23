import pandas as pd
import pytest

from experiments.data.countries import SRC, entities, proportions


@pytest.fixture(scope="module")
def data():
    questions = pd.read_csv(SRC / "questions.csv", index_col="id")["question"]
    answers = pd.read_csv(SRC / "answers.csv", index_col="iso3").drop(columns="name")[questions.index]
    return questions, answers


def parse(text):
    # mirrors TextDataClass.turn_text_into_tokens, whose str.strip removes characters, not a suffix
    return text.strip("<EOP>").split("<EOP>")[0].strip("<EOS>").split("<EOS>")


def test_unknowns_skipped_and_ids_line_up(data):
    questions, answers = data
    for (text, qids), (_, row) in zip(entities(questions, answers), answers.iterrows()):
        pairs = parse(text)
        assert len(pairs) == len(qids) == row.notna().sum()
        for pair, qid in zip(pairs, qids):
            question, answer = pair.split("\n<Answer>")
            assert question == questions.iloc[qid]
            assert answer.strip() == {1: "Yes", 0: "No"}[int(row.iloc[qid])]


def test_proportions(data):
    questions, answers = data
    props = proportions(questions, answers)
    assert len(props) == len(questions)
    for qid, shares in props.items():
        assert set(shares) <= {"Yes", "No"}
        assert sum(shares.values()) == pytest.approx(1)
        assert shares.get("Yes", 0) == pytest.approx(answers.iloc[:, qid].dropna().mean())
