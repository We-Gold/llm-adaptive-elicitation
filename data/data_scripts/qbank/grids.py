import math

import pandas as pd

# Target share of entities answering yes, per tail: the median split down to the top / bottom 5%.
UPPER_TAIL = (0.5, 0.25, 0.1, 0.05)
LOWER_TAIL = (0.25, 0.1, 0.05)
MEDIAN = 0.5

# Round numbers on a log scale: 1, 2, 3, 5, 10, 20, 30, 50, ...
ROUND_MANTISSAS = (1, 2, 3, 5)
MIN_LOG_VALUE = 1e-9  # log grids start here when the data includes 0
ROUNDING_DIGITS = 10  # removes float noise from linear grid steps (0.1 * 3 -> 0.3)

LARGE_NUMBER_WORDS = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))

ABOVE, BELOW = "above", "below"


def fmt_number(number: float) -> str:
    """Format a threshold for question text: 1e7 -> "10 million", 50000 -> "50,000", 0.5 -> "0.5"."""

    # Spell large numbers with the largest word that fits
    for size, word in LARGE_NUMBER_WORDS:
        if abs(number) >= size:
            return f"{number / size:g} {word}"

    return f"{number:,.0f}" if number == int(number) else f"{number:g}"


def log_grid(low: float, high: float) -> list[float]:
    """List the round numbers (ROUND_MANTISSAS x 10^k) covering [low, high], as threshold candidates."""

    low = max(low, MIN_LOG_VALUE)
    decades = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)

    return [mantissa * 10**exponent for exponent in decades for mantissa in ROUND_MANTISSAS]


def linear_grid(low: float, high: float, step: float) -> list[float]:
    """List the multiples of `step` covering [low, high], as threshold candidates."""

    multiples = range(math.floor(low / step), math.ceil(high / step) + 1)

    return [round(step * multiple, ROUNDING_DIGITS) for multiple in multiples]


def pick_thresholds(values: pd.Series, step: float | None = None, fixed: tuple = (),
                    upper: tuple = UPPER_TAIL, lower: tuple = LOWER_TAIL) -> dict[float, str]:
    """Pick round-number thresholds near the target shares and return them as {threshold: ABOVE or BELOW}.

    ABOVE thresholds are for "more than x?" questions (upper tail), BELOW for
    "less than x?" (lower tail). `step` switches from a logarithmic to a
    linear grid. `fixed` adds thresholds that are natural regardless of the
    data (the equator, for example), on whichever side is the minority.
    """

    # Build the candidate grid over the observed range
    values = values.dropna().astype(float)
    grid = linear_grid(values.min(), values.max(), step) if step else log_grid(values.min(), values.max())

    picked = {}

    # Pick the upper-tail thresholds: the round number whose yes share comes closest to each target share
    for target in upper:
        picked.setdefault(min(grid, key=lambda v: abs((values > v).mean() - target)), ABOVE)

    # Pick the lower-tail thresholds, keeping the side already picked for a shared threshold
    for target in lower:
        picked.setdefault(min(grid, key=lambda v: abs((values < v).mean() - target)), BELOW)

    # Add the fixed thresholds on their minority side
    for threshold in fixed:
        share_above = (values > threshold).mean()
        picked[threshold] = ABOVE if share_above <= MEDIAN else BELOW

    return dict(sorted(picked.items()))
