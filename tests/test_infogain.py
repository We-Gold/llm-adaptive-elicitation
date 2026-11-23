import itertools
import math

import pytest
import torch
from omegaconf import OmegaConf

from experiments.bank import CountryBank
from experiments.histories import HistorySampler, explicit_examples
from experiments.infogain import LN2, binary_entropy, info_gain, posterior, predict_yes, smooth_answers
from experiments.paths import ROOT

NAN = float("nan")

# Use four countries and three questions, each splitting the countries in half
TOY_ANSWERS = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=torch.float64)


@pytest.fixture(scope="module")
def bank():
    return CountryBank.load()


@pytest.fixture(scope="module")
def split_cfg():
    return OmegaConf.load(ROOT / "conf" / "split" / "by_group.yaml")


@pytest.fixture(scope="module")
def split(bank, split_cfg):
    return bank.split(**split_cfg)


def test_hard_answers_reduce_to_eq8():
    # Check every question splits the countries evenly before any answer
    assert info_gain(posterior(TOY_ANSWERS, []), TOY_ANSWERS).tolist() == pytest.approx([LN2, LN2, LN2])

    # Answer yes to question 0: only countries 0 and 1 remain, and only question 1 still splits them
    country_probs = posterior(TOY_ANSWERS, [(0, 1)])
    assert country_probs.tolist() == pytest.approx([0.5, 0.5, 0, 0])
    assert info_gain(country_probs, TOY_ANSWERS).tolist() == pytest.approx([0, LN2, 0])
    assert predict_yes(country_probs, TOY_ANSWERS).tolist() == pytest.approx([1, 0.5, 0])


def test_smoothing_keeps_the_best_question():
    history, label_smoothing = [(0, 1)], 0.1
    smoothed = smooth_answers(TOY_ANSWERS, label_smoothing)
    hard = info_gain(posterior(TOY_ANSWERS, history), TOY_ANSWERS)
    soft = info_gain(posterior(smoothed, history), smoothed)
    assert soft.argmax() == hard.argmax()

    # Check IG drops by roughly the constant H_b(eps); not exactly, since ruled-out countries keep some mass
    assert float(soft.max()) < float(hard.max()) - binary_entropy(torch.tensor(label_smoothing)).item() + 0.05


def test_unknown_answers_are_neutral():
    answers = torch.tensor([[1, NAN], [0, 1], [0, 0]], dtype=torch.float64)

    # Answer yes to question 1, whose answer for country 0 is unknown: country 0 stays possible
    assert posterior(answers, [(1, 1)]).tolist() == pytest.approx([0.5, 0.5, 0])

    # Check question 1's information gain counts only countries 1 and 2
    assert info_gain(posterior(answers, []), answers[:, [1]]).item() == pytest.approx(LN2)


def test_split_is_disjoint_and_keeps_groups(bank, split, split_cfg):
    assert sorted(split["train"] + split["val"] + split["test"]) == list(range(bank.n_questions))

    # Check every group small enough to keep whole lands in one split
    groups = bank.questions["group"]
    sizes = groups.value_counts()
    for group in sizes[sizes <= split_cfg.split_groups_over].index:
        members = set(groups[groups == group].index)
        assert sum(bool(members & set(questions)) for questions in split.values()) == 1, group

    # Check the same seed gives the same split
    assert bank.split(**split_cfg) == split


def test_explicit_examples_match_matrix(bank):
    questions = [0, 5, 17]
    examples = list(explicit_examples(bank, questions))
    assert len(examples) == int((~bank.answers[:, questions].isnan()).sum())
    for example in examples[:50]:
        assert example.answer == bank.answers[example.country, example.question].item()


@pytest.mark.parametrize("history_policy", ["random", "oracle_greedy", "mix"])
def test_history_targets_are_exact(bank, split, history_policy):
    questions = split["train"]
    sampler = HistorySampler(bank, questions, max_len=6, history_policy=history_policy, seed=3)
    for example in itertools.islice(sampler, 20):
        asked = [question for question, _ in example.history]

        # Check the history holds the hidden country's own answers to training questions
        assert all(bank.answers[example.country, q].item() == a for q, a in example.history)
        assert example.question in questions and example.question not in asked
        assert all(question in questions for question in asked)

        # Check the targets against a brute-force count over the countries consistent with the history (Eq. 8)
        consistent = [country for country in range(bank.n_countries)
                      if all(math.isnan(bank.answers[country, q]) or bank.answers[country, q] == a
                             for q, a in example.history)]
        column = bank.answers[consistent, example.question]
        share = float(column[~column.isnan()].mean())
        assert example.p_yes == pytest.approx(share)
        assert example.info_gain == pytest.approx(float(binary_entropy(torch.tensor(share))))
