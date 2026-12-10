import math

import torch

LN2 = math.log(2)

# Floor for a question's total posterior weight, so a question no plausible country answers divides by ~0, not 0
MIN_WEIGHT = 1e-30


def binary_entropy(probability: torch.Tensor) -> torch.Tensor:
    """Compute the entropy of a yes/no answer with P(yes) = p, H_b(p) in nats (Eq. 1), elementwise, defining
    0 log 0 = 0."""

    probability = probability.clamp(0, 1)

    return -(torch.xlogy(probability, probability) + torch.xlogy(1 - probability, 1 - probability))


def smooth_answers(p_yes: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    """Move 0/1 answers to eps / 1-eps, so one wrong answer no longer rules a country out."""
    return p_yes if label_smoothing == 0 else label_smoothing + (1 - 2 * label_smoothing) * p_yes


def log_posterior(p_yes: torch.Tensor, history: list, prior: torch.Tensor | None = None) -> torch.Tensor:
    """Update the prior over countries with each answer in the history (Eq. 3), and return the log probabilities.

    p_yes is a [n_countries, n_questions] matrix of P(yes | country, question); history is [(question, answer)]
    with answer 1 / 0. An unknown (NaN) answer neither supports nor rules out a country. Countries the history
    rules out get -inf (only possible without label smoothing).
    """

    n_countries = p_yes.shape[0]

    # Use a uniform prior unless one is given
    if prior is None:
        log_probs = torch.full((n_countries,), -math.log(n_countries), dtype=p_yes.dtype)
    else:
        log_probs = prior.log()

    # Multiply in each answer's likelihood, skipping unknown answers
    for question, answer in history:
        column = p_yes[:, question]
        likelihood = column if answer else 1 - column
        log_probs = log_probs + torch.where(column.isnan(), 0.0, likelihood.log())

    # Normalize the log probabilities
    return log_probs - torch.logsumexp(log_probs, 0)


def posterior(p_yes: torch.Tensor, history: list, prior: torch.Tensor | None = None) -> torch.Tensor:
    """Compute how likely each country is given the answers so far, P(country | history) (Eq. 3); see
    log_posterior."""
    return log_posterior(p_yes, history, prior).exp()


def _known_weights(country_probs: torch.Tensor, p_yes_columns: torch.Tensor) -> torch.Tensor:
    """Weight each country by its posterior per question, renormalized over countries whose answer is known."""

    weights = country_probs[:, None] * ~p_yes_columns.isnan()

    return weights / weights.sum(0).clamp_min(MIN_WEIGHT)


def predict_yes(country_probs: torch.Tensor, p_yes_columns: torch.Tensor) -> torch.Tensor:
    """Predict P(yes | history) for each question column, averaging P(yes | country) over the posterior."""

    weights = _known_weights(country_probs, p_yes_columns)

    return (weights * p_yes_columns.nan_to_num()).sum(0)


def info_gain(country_probs: torch.Tensor, p_yes_columns: torch.Tensor) -> torch.Tensor:
    """Compute each question column's expected information gain in nats (Eqs. 4 and 7).

    That is the entropy of the predicted answer minus the expected entropy of each country's answer, so a question
    gains most when the plausible countries split evenly and each answers it confidently.
    """

    weights = _known_weights(country_probs, p_yes_columns)
    known_p_yes = p_yes_columns.nan_to_num()

    return binary_entropy((weights * known_p_yes).sum(0)) - (weights * binary_entropy(known_p_yes)).sum(0)


def target_info_gain(country_probs: torch.Tensor, candidate_columns: torch.Tensor,
                     target_columns: torch.Tensor) -> torch.Tensor:
    """Compute each candidate's expected drop in the mean entropy of the target predictions: the sequence
    elicitor's target-directed rule, with exact Bayes over a P(yes | country, question) matrix in place of a model.

    For each candidate, each answer updates the posterior (an unknown answer leaves a country's weight alone), the
    targets are predicted under it, and the entropies are averaged, weighted by the predicted answer.
    """

    # Measure the targets' entropy now, and how likely each candidate's answer is
    entropy_now = binary_entropy(predict_yes(country_probs, target_columns)).mean()
    known, p_yes = ~candidate_columns.isnan(), candidate_columns.nan_to_num()
    p_answer_yes = predict_yes(country_probs, candidate_columns)
    expected_after = torch.zeros(candidate_columns.shape[1], dtype=country_probs.dtype)

    # Add the targets' expected entropy after a yes and after a no answer
    for likelihood, weight in ((p_yes, p_answer_yes), (1 - p_yes, 1 - p_answer_yes)):
        # Update the posterior on this answer, and add the targets' entropy under it, weighted by its chance
        updated = country_probs[:, None] * torch.where(known, likelihood, 1.0)
        updated = updated / updated.sum(0).clamp_min(MIN_WEIGHT)
        entropy_after = torch.stack([binary_entropy(predict_yes(column, target_columns)).mean()
                                     for column in updated.T])
        expected_after += weight * entropy_after

    return entropy_now - expected_after
