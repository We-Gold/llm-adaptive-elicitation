import itertools
import math

import pytest
import torch
from omegaconf import OmegaConf

from experiments.bank import CountryBank
from experiments.histories import HistorySampler, explicit_examples
from experiments.infogain import (LN2, binary_entropy, info_gain, posterior, predict_yes, smooth_answers,
                                   target_info_gain)
from experiments.paths import ROOT

NAN = float("nan")

# Use four countries and three questions, each splitting the countries in half
TOY_ANSWERS = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=torch.float64)


@pytest.fixture(scope="module")
def bank():
    return CountryBank.load()


def load_split(name):
    """A split config as a run with seed 0 resolves it."""
    return OmegaConf.merge(OmegaConf.load(ROOT / "conf" / "split" / f"{name}.yaml"), {"seed": 0})


@pytest.fixture(scope="module")
def split_cfg():
    return load_split("by_group")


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


def test_target_info_gain_matches_the_answer_it_reveals():
    # Questions 0 and 1 split the four toy countries independently; the target is question 0 itself
    probs = torch.full((4,), 0.25, dtype=torch.float64)
    gains = target_info_gain(probs, TOY_ANSWERS[:, [0, 1]], TOY_ANSWERS[:, [0]])
    # Asking the target reveals it (gain ln 2); an independent question tells nothing about it
    assert gains[0].item() == pytest.approx(LN2)
    assert gains[1].item() == pytest.approx(0.0, abs=1e-12)
    # Question 2 is the target's complement, so it reveals the target too
    assert target_info_gain(probs, TOY_ANSWERS[:, [2]], TOY_ANSWERS[:, [0]])[0].item() == pytest.approx(LN2)


def test_target_info_gain_ignores_unknown_answers():
    probs = torch.full((4,), 0.25, dtype=torch.float64)
    candidate = torch.tensor([[1.0], [NAN], [0.0], [NAN]], dtype=torch.float64)
    gain = target_info_gain(probs, candidate, TOY_ANSWERS[:, [0]])[0].item()
    assert 0 < gain < LN2 and math.isfinite(gain)


def test_country_split_holds_out_countries_and_shares_questions(bank, split, split_cfg):
    cfg = load_split("by_country")
    questions, countries = bank.split(**cfg), bank.split_countries(**cfg)
    assert sorted(countries["train"] + countries["val"] + countries["test"]) == list(range(bank.n_countries))
    assert [len(countries[name]) for name in ("train", "val", "test")] == [136, 29, 30]

    # Training sees every question; val and test ask the group split's, so both splits score the same questions
    assert questions["train"] == list(range(bank.n_questions))
    assert questions["val"] == split["val"] and questions["test"] == split["test"]

    # Splits that hold out questions give every part every country
    assert all(part == list(range(bank.n_countries)) for part in bank.split_countries(**split_cfg).values())


def test_held_out_countries_never_reach_training(bank):
    countries = bank.split_countries(**load_split("by_country"))
    train = set(countries["train"])
    assert {example.country for example in explicit_examples(bank, [0, 1, 2], countries["train"])} <= train

    # The sampler hides only training countries, and its exact targets come from their answers alone
    sampler = HistorySampler(bank, list(range(bank.n_questions)), max_len=4, seed=0, countries=countries["train"])
    examples = list(itertools.islice(sampler, 50))
    assert {example.country for example in examples} <= train
    for example in examples[:10]:
        consistent = [c for c in countries["train"]
                      if all(bank.answers[c, q].isnan() or bank.answers[c, q] == a for q, a in example.history)
                      and not bank.answers[c, example.question].isnan()]
        expected = sum(float(bank.answers[c, example.question]) for c in consistent) / len(consistent)
        assert example.p_yes == pytest.approx(expected)


def test_sampler_without_countries_is_unchanged(bank):
    # Passing every country explicitly gives the same stream as the default
    questions = list(range(40))
    default = list(itertools.islice(HistorySampler(bank, questions, seed=3), 20))
    explicit = list(itertools.islice(HistorySampler(bank, questions, seed=3, countries=range(bank.n_countries)), 20))
    assert default == explicit


def test_countries_and_questions_split_scores_each_setting_on_its_parts(bank, split):
    both = load_split("countries_and_questions")
    assert bank.split(**both) == split   # questions: the group split
    countries = bank.split_countries(**both)
    assert countries == bank.split_countries(**{**both, "unit": "country"})
    for part in ("val", "test"):
        blocks = bank.eval_blocks(part, ["new_questions", "new_countries", "new_both"], **both)
        assert blocks["new_questions"] == (countries["train"], split[part])
        assert blocks["new_countries"] == (countries[part], split["train"])
        assert blocks["new_both"] == (countries[part], split[part])

    # A split that holds out only questions has every country in every part, and no new countries to score
    group = {**both, "unit": "group"}
    assert bank.eval_blocks("val", ["new_questions"], **group) == {
        "new_questions": (list(range(bank.n_countries)), split["val"])}
    with pytest.raises(ValueError, match="holds out countries"):
        bank.eval_blocks("val", ["new_countries"], **group)


def test_countries_and_questions_training_never_sees_held_out_countries_or_questions(bank):
    both = load_split("countries_and_questions")
    split, countries = bank.split(**both), bank.split_countries(**both)
    sampler = HistorySampler(bank, split["train"], max_len=15, seed=0, countries=countries["train"])
    for example in itertools.islice(sampler, 200):
        assert example.country in countries["train"]
        assert {question for question, _ in example.history} | {example.question} <= set(split["train"])


def test_explicit_target_elicitor_scores_its_table_by_target_information():
    from experiments.elicitors.explicit import ExplicitElicitor, ExplicitTargetElicitor
    table = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.2, 0.2], [0.1, 0.9, 0.7], [0.2, 0.1, 0.9]], dtype=torch.float64)
    target, country = ExplicitTargetElicitor("unused"), ExplicitElicitor("unused")
    for elicitor in (target, country):
        elicitor.set_matrix(table)
    history = [(1, 1)]
    probs = posterior(table, history)
    assert torch.allclose(target.scores(history, [0, 2], [1]), target_info_gain(probs, table[:, [0, 2]], table[:, [1]]))
    assert torch.allclose(country.scores(history, [0, 2], [1]), info_gain(probs, table[:, [0, 2]]))
