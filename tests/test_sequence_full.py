"""Transcript-format training of the implicit and sequence approaches: the transcript format, finding the answer positions,
scoring them in one pass, and sampling transcripts."""
import pytest
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

from experiments.bank import CountryBank
from experiments.elicitors.qa_model import (QAModel, encode_transcripts, load_tokenizer, sequence_prompt,
                                            sequence_transcript)
from experiments.histories import TranscriptSampler
from experiments.paths import ROOT
from experiments.train import TASKS

PAIRS = [("Is it in Europe?", 1), ("Is it landlocked?", 0), ("Does it border France?", 1)]


@pytest.fixture(scope="module")
def bank():
    return CountryBank.load()


@pytest.fixture(scope="module")
def split_cfg():
    return OmegaConf.merge(OmegaConf.load(ROOT / "conf" / "split" / "countries_and_questions.yaml"), {"seed": 0})


def transcript_task(bank, approach, *overrides, max_length):
    """A transcript-format task as training builds it, on the default split."""
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose("train", overrides=[f"approach={approach}", "approach.format=transcript", "backbone=gpt2",
                                          "approach.lr=1e-4", "approach.label_smoothing=0", *overrides])
    return TASKS[(approach, "transcript")](cfg.approach, bank, bank.split(**cfg.split), 0,
                                           bank.split_countries(**cfg.split),
                                           bank.eval_blocks("val", ["new_questions"], **cfg.split),
                                           tokenizer=load_tokenizer("gpt2"), max_length=max_length)


def test_prompt_is_the_transcript_up_to_each_answer():
    text, ends = sequence_transcript(PAIRS)
    for i, end in enumerate(ends):
        assert text[:end] == sequence_prompt(PAIRS[:i], PAIRS[i][0])
        assert text[:end].endswith("\nA:")


@pytest.mark.parametrize("base", ["gpt2", "meta-llama/Llama-3.1-8B"])
def test_answer_positions_match_the_prompt_tokens(base):
    # The tokens up to each answer position are exactly the tokens of that answer's prompt, so training and
    # inference see the same input
    tokenizer = load_tokenizer(base)
    text, ends = sequence_transcript(PAIRS)
    (ids,), (positions,), (kept,) = encode_transcripts(tokenizer, [text], [ends], max_length=10_000)
    assert all(kept)
    for i, position in enumerate(positions):
        assert ids[:position + 1] == tokenizer(sequence_prompt(PAIRS[:i], PAIRS[i][0])).input_ids


def test_answers_past_max_length_are_dropped():
    tokenizer = load_tokenizer("gpt2")
    text, ends = sequence_transcript(PAIRS)
    (_,), (full,), _ = encode_transcripts(tokenizer, [text], [ends], max_length=10_000)
    (ids,), (positions,), (kept,) = encode_transcripts(tokenizer, [text], [ends], max_length=full[1] + 1)
    assert kept == [True, True, False] and positions == full[:2] and len(ids) == full[1] + 1


def test_one_pass_scores_every_answer_as_its_prompt_does():
    with initialize(version_base=None, config_path="../conf"):
        backbone = compose("train", overrides=["backbone=gpt2"]).backbone
    model = QAModel(backbone).eval()
    texts_ends = [sequence_transcript(PAIRS), sequence_transcript(PAIRS[1:])]
    texts, ends = zip(*texts_ends)
    ids, positions, _ = encode_transcripts(model.tokenizer, list(texts), list(ends), backbone.max_length)
    with torch.no_grad():
        packed = model.forward_positions(ids, positions)
        prompts = [sequence_prompt(pairs[:i], pairs[i][0]) for pairs in (PAIRS, PAIRS[1:]) for i in range(len(pairs))]
        one_by_one = torch.cat([model([prompt]) for prompt in prompts])
    assert torch.allclose(packed, one_by_one, atol=1e-4)


def test_transcripts_use_only_training_countries_and_questions(bank, split_cfg):
    questions = bank.split(**split_cfg)["train"][:200]
    countries = bank.split_countries(**split_cfg)["train"]
    samples = [TranscriptSampler(bank, questions, max_pairs=30, seed=3, countries=countries)
               for _ in range(2)]
    for _ in range(20):
        first, second = samples[0].sample(), samples[1].sample()
        assert first == second   # same seed, same stream
        asked = [question for question, _ in first.pairs]
        assert first.country in countries and set(asked) <= set(questions)
        assert len(asked) == len(set(asked)) == min(30, len(bank.known_questions(first.country, questions)))
        assert all(answer == bank.answers[first.country, question] for question, answer in first.pairs)


def test_task_trains_on_every_answer_and_validates_on_single_answers(bank):
    task = transcript_task(bank, "sequence", "approach.n_val=20", "approach.transcript.max_pairs=50", max_length=200)
    examples = [next(iter(task.train_stream(0))) for _ in range(3)]
    batch = task.batch(examples)
    assert len(batch.targets) == sum(len(positions) for positions in batch.positions)
    assert all(len(ids) <= 200 for ids in batch.token_ids)
    assert 3 < len(batch.targets) < 3 * 50   # several answers each, cut to fit max_length

    val = task.batch(task.val_sets["new_questions"])
    assert val.positions is None and len(val.targets) == 20
    assert all(prompt.endswith("\nA:") for prompt in val.prompts)


def test_transcript_soft_labels_are_the_exact_prefix_posterior(bank, split_cfg):
    from experiments.infogain import posterior, predict_yes
    questions = bank.split(**split_cfg)["train"]
    countries = bank.split_countries(**split_cfg)["train"]
    sampler = TranscriptSampler(bank, questions, max_pairs=40, seed=1, countries=countries, soft_labels=True)
    for _ in range(3):
        example = sampler.sample()
        for t, (question, _) in enumerate(example.pairs):
            expected = predict_yes(posterior(sampler.p_yes, example.pairs[:t]),
                                   sampler.p_yes[:, [question]])
            assert example.p_yes[t] == pytest.approx(float(expected), abs=1e-9)


def test_implicit_transcripts_train_on_soft_labels(bank):
    task = transcript_task(bank, "implicit", "approach.n_val=10", "approach.transcript.max_pairs=30", max_length=300)
    examples = [task.sampler.sample() for _ in range(2)]
    batch = task.batch(examples)
    assert len(batch.targets) == sum(len(positions) for positions in batch.positions)
    assert batch.targets[0] == pytest.approx(examples[0].p_yes[0])   # first answer: the base rate, not 0/1
    assert 0 < batch.targets[0] < 1
