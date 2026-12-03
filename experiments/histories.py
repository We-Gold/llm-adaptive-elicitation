import argparse
import itertools
import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.bank import CountryBank
from experiments.infogain import MIN_WEIGHT, info_gain, posterior, predict_yes, smooth_answers
from experiments.paths import ROOT

HISTORY_POLICIES = ("random", "oracle_greedy", "mix")
CANDIDATE_POOLS = ("any", "known")
TRANSCRIPT_ORDERS = ("random", "mix")


@dataclass
class ExplicitExample:
    """One known cell of the answer matrix: the explicit model learns P(yes | country, question)."""
    country: int
    question: int
    answer: float


@dataclass
class ImplicitExample:
    """A hidden country's answers so far, a candidate question, and its exact targets (Eqs. 6-8)."""
    country: int
    history: list[tuple[int, int]]   # [(question, answer 1 / 0)]
    question: int
    p_yes: float                     # P*(yes | history, question): target of the yes_prob head
    info_gain: float                 # IG*(question | history) in nats: target of the regression head


@dataclass
class TranscriptExample:
    """One hidden country's answers to a sequence of its known questions, all trained on at once."""
    country: int
    pairs: list[tuple[int, int]]     # [(question, answer 1 / 0)], in the order written
    p_yes: list[float] | None = None   # with soft labels: P*(yes | the pairs before, question), per pair


def transcript_p_yes(p_yes: torch.Tensor, pairs: list[tuple[int, int]]) -> list[float]:
    """The exact P*(yes | answers before it, question) for every pair of a transcript (Eqs. 6-8), from the
    sampler's [countries, questions] answer matrix: the soft label the implicit model learns at each answer.
    Same as predict_yes(posterior(p_yes, pairs[:t]), column) for each t, in one pass."""
    questions = [question for question, _ in pairs]
    answers = torch.tensor([answer for _, answer in pairs], dtype=p_yes.dtype)
    columns = p_yes[:, questions]                                     # [countries, pairs]

    # Log-likelihood of each answer per country (unknown answers are neutral), summed over the pairs before it
    likelihood = torch.where(answers.bool(), columns, 1 - columns)
    log_likelihood = torch.where(columns.isnan(), 0.0, likelihood.log())
    before = torch.cat([torch.zeros_like(log_likelihood[:, :1]),          # exclusive prefix sums (shifted, since
                        torch.cumsum(log_likelihood, 1)[:, :-1]], 1)      # -inf - -inf would be NaN)
    log_posterior = before - torch.logsumexp(before, 0)

    # Average each question's answers over the posterior, among countries whose answer is known
    weights = log_posterior.exp() * ~columns.isnan()
    weights = weights / weights.sum(0).clamp_min(MIN_WEIGHT)
    return (weights * columns.nan_to_num()).sum(0).tolist()


def explicit_examples(bank: CountryBank, questions: list[int],
                      countries: list[int] | None = None) -> Iterator[ExplicitExample]:
    """Yield an example for every (country, question) cell over these questions (and countries, default all)
    whose answer is known."""
    countries = list(range(bank.n_countries)) if countries is None else list(countries)
    answers = bank.answers[countries][:, questions]
    for row, column in (~answers.isnan()).nonzero().tolist():
        yield ExplicitExample(countries[row], questions[column], float(answers[row, column]))


class HistorySampler:
    """An endless stream of ImplicitExamples over a set of questions; the same seed gives the same stream.

    history_policy picks each history question:
      random         uniformly among the unasked questions
      oracle_greedy  by exact information gain, sampled from softmax(IG / temperature) (0 = argmax), so histories
                     resemble those a good selector produces at test time
      mix            oracle_greedy, but each step is random with probability random_frac

    candidates picks the question after the history: "any" unasked question, or only those whose answer is
    known for the hidden country (needed when training on the country's actual answer).

    countries (default all) are the ones hidden, and the only ones the exact targets' posterior considers, so a
    held-out country's answers never reach training.
    """

    def __init__(self, bank: CountryBank, questions: list[int], max_len=10, history_policy="mix",
                 temperature=0.05, random_frac=0.5, target_eps=0.0, candidates="any", seed=0,
                 countries: list[int] | None = None):
        if history_policy not in HISTORY_POLICIES:
            raise ValueError(f"unknown history_policy {history_policy!r}; choose from {HISTORY_POLICIES}")
        if candidates not in CANDIDATE_POOLS:
            raise ValueError(f"unknown candidates {candidates!r}; choose from {CANDIDATE_POOLS}")
        self.bank, self.questions = bank, list(questions)
        self.countries = list(range(bank.n_countries)) if countries is None else list(countries)
        self.p_yes = smooth_answers(bank.answers[self.countries], target_eps)   # rows: self.countries
        self.max_len, self.history_policy = max_len, history_policy
        self.temperature, self.random_frac, self.candidates = temperature, random_frac, candidates
        self.rng = random.Random(seed)
        self.torch_rng = torch.Generator().manual_seed(seed)

    def __iter__(self) -> Iterator[ImplicitExample]:
        while True:
            yield self.sample()

    def sample(self) -> ImplicitExample:
        """Hide a random country, ask it a random number of questions, then pick a candidate and score it."""
        # Hide a country and ask it some of the questions it has answers to
        country = self.rng.choice(self.countries)
        known = self.bank.known_questions(country, self.questions)
        length = self.rng.randint(0, min(self.max_len, len(known) - 1))
        history = self._ask(country, known, length)

        # Pick an unasked candidate; with "any", its answer for this country may be unknown, since the exact
        # targets don't use it
        asked = {question for question, _ in history}
        pool = known if self.candidates == "known" else self.questions
        candidate = self.rng.choice([q for q in pool if q not in asked])

        # Compute its exact targets from the posterior over the sampler's countries
        country_probs = posterior(self.p_yes, history)
        column = self.p_yes[:, [candidate]]
        return ImplicitExample(country, history, candidate, float(predict_yes(country_probs, column)),
                               float(info_gain(country_probs, column)))

    def _ask(self, country: int, known: list[int], length: int) -> list[tuple[int, int]]:
        """Ask the country `length` of its known questions, chosen by the history policy, and record its answers."""
        history, unasked = [], list(known)
        for _ in range(length):
            question = self._next_question(history, unasked)
            unasked.remove(question)
            history.append((question, int(self.bank.answers[country, question])))
        return history

    def _next_question(self, history: list[tuple[int, int]], unasked: list[int]) -> int:
        """Choose the next history question by the history policy."""
        # Take a random step
        if self.history_policy == "random" or (self.history_policy == "mix" and self.rng.random() < self.random_frac):
            return self.rng.choice(unasked)

        # Take a greedy step: the most informative question, or a softmax sample around it
        gains = info_gain(posterior(self.p_yes, history), self.p_yes[:, unasked])
        if self.temperature == 0:
            return unasked[int(gains.argmax())]
        weights = torch.softmax(gains / self.temperature, 0)
        return unasked[int(torch.multinomial(weights, 1, generator=self.torch_rng))]


class TranscriptSampler:
    """An endless stream of TranscriptExamples, as Wang et al. (2025) meta-train: a training country's known
    questions in some order, with its answers. The model is trained on every answer at once (each given the ones
    before it), so a transcript holds as many training examples as it has answers.

    order: "random" shuffles the questions (as Wang et al.); "mix" picks the first mix_len by HistorySampler's mix
    policy, so the early answers follow histories like those a good selector builds, and shuffles the rest.
    max_pairs caps the questions per transcript; the trainer keeps only those that fit in the model's max_length.
    soft_labels adds the exact P*(yes) at every pair (over the sampler's countries), for the implicit model.
    """

    def __init__(self, bank: CountryBank, questions: list[int], order="random", max_pairs=64, mix_len=15,
                 seed=0, countries: list[int] | None = None, soft_labels=False, **history_kwargs):
        if order not in TRANSCRIPT_ORDERS:
            raise ValueError(f"unknown order {order!r}; choose from {TRANSCRIPT_ORDERS}")
        self.bank, self.questions, self.order = bank, list(questions), order
        self.max_pairs, self.mix_len, self.soft_labels = max_pairs, mix_len, soft_labels
        self.rng = random.Random(seed)
        self.history = HistorySampler(bank, questions, history_policy="mix", seed=seed + 1, countries=countries,
                                      **history_kwargs)
        self.countries = self.history.countries

    def __iter__(self) -> Iterator[TranscriptExample]:
        while True:
            yield self.sample()

    def sample(self) -> TranscriptExample:
        """Hide a random country and write its answers to up to max_pairs of its known questions."""
        country = self.rng.choice(self.countries)
        known = self.bank.known_questions(country, self.questions)
        n_pairs = min(self.max_pairs, len(known))
        if self.order == "mix":
            first = self.history._ask(country, known, min(self.mix_len, n_pairs))
            asked = {question for question, _ in first}
            rest = [question for question in known if question not in asked]
            questions = [question for question, _ in first] + self.rng.sample(rest, n_pairs - len(first))
        else:
            questions = self.rng.sample(known, n_pairs)
        pairs = [(question, int(self.bank.answers[country, question])) for question in questions]
        return TranscriptExample(country, pairs, transcript_p_yes(self.history.p_yes, pairs) if self.soft_labels
                                 else None)


def write_jsonl(path: Path, examples) -> None:
    """Write each example as one JSON line."""
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(asdict(example)) + "\n")


def main():
    """Write a frozen sample of both example types to JSONL, with the split and history settings from conf/."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", default="train", help="train, val or test questions")
    parser.add_argument("--n", type=int, default=10000, help="number of implicit examples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed_data" / "countries" / "elicit")
    args = parser.parse_args()

    # Use the same split and history settings as training
    split_cfg = OmegaConf.load(ROOT / "conf" / "split" / "by_group.yaml")
    history_cfg = OmegaConf.load(ROOT / "conf" / "task" / "implicit.yaml").history
    bank = CountryBank.load()
    questions = bank.split(**split_cfg)[args.split]

    # Write every explicit example, and a fixed number of implicit ones
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / f"explicit_{args.split}.jsonl", explicit_examples(bank, questions))
    sampler = HistorySampler(bank, questions, seed=args.seed, **history_cfg)
    write_jsonl(args.out / f"implicit_{args.split}.jsonl", itertools.islice(sampler, args.n))
    print(f"wrote explicit_{args.split}.jsonl and {args.n} examples to implicit_{args.split}.jsonl in {args.out}")


if __name__ == "__main__":
    main()
