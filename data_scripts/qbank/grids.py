"""Round-number thresholds and number formatting for threshold questions."""

import math

import pandas as pd

# Target share of entities answering yes, per tail: the median split down to the top / bottom 5%.
UPPER_TAIL = (0.5, 0.25, 0.1, 0.05)
LOWER_TAIL = (0.25, 0.1, 0.05)
MEDIAN = 0.5

# Round numbers on a log scale: 1, 2, 3, 5, 10, 20, 30, 50, ...
ROUND_MANTISSAS = (1, 2, 3, 5)
MIN_LOG_VALUE = 1e-9  # log grids start here when the data includes 0

LARGE_NUMBER_WORDS = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))

ABOVE, BELOW = "above", "below"


def fmt_number(x: float) -> str:
    """1e7 -> "10 million", 50000 -> "50,000", 0.5 -> "0.5"."""
    for size, word in LARGE_NUMBER_WORDS:
        if abs(x) >= size:
            return f"{x / size:g} {word}"
    return f"{x:,.0f}" if x == int(x) else f"{x:g}"


def log_grid(lo: float, hi: float) -> list[float]:
    """Round numbers (ROUND_MANTISSAS x 10^k) covering [lo, hi]."""
    lo = max(lo, MIN_LOG_VALUE)
    decades = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
    return [m * 10**k for k in decades for m in ROUND_MANTISSAS]


def linear_grid(lo: float, hi: float, step: float) -> list[float]:
    """Multiples of `step` covering [lo, hi]."""
    return [round(step * k, 10) for k in range(math.floor(lo / step), math.ceil(hi / step) + 1)]


def pick_thresholds(values: pd.Series, step: float | None = None, fixed=(),
                    upper=UPPER_TAIL, lower=LOWER_TAIL) -> dict[float, str]:
    """Round-number thresholds near the target shares, as {threshold: ABOVE or BELOW}.

    ABOVE thresholds are for "more than x?" questions (upper tail), BELOW for
    "less than x?" (lower tail). `step` switches from a logarithmic to a
    linear grid. `fixed` adds thresholds that are natural regardless of the
    data (the equator, for example), on whichever side is the minority.
    """
    values = values.dropna().astype(float)
    grid = linear_grid(values.min(), values.max(), step) if step else log_grid(values.min(), values.max())

    # For each target share, the round number that comes closest to it.
    picked = {}
    for target in upper:
        picked.setdefault(min(grid, key=lambda v: abs((values > v).mean() - target)), ABOVE)
    for target in lower:
        picked.setdefault(min(grid, key=lambda v: abs((values < v).mean() - target)), BELOW)
    for x in fixed:
        picked[x] = ABOVE if (values > x).mean() <= MEDIAN else BELOW
    return dict(sorted(picked.items()))
