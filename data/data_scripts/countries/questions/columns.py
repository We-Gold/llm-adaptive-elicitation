"""Source names and column helpers shared by the question modules."""

from collections.abc import Callable

import pandas as pd

from .parsing import fb_number

# Source names shown in questions.csv.
WIKIDATA = "Wikidata"
WORLD_BANK = "World Bank"
FACTBOOK = "CIA Factbook"
UN_M49 = "UN M49"
WB_OR_WD = f"{WORLD_BANK} ({WIKIDATA} fallback)"

ColumnFn = Callable[[pd.DataFrame], pd.Series]


def fallback(primary: str, secondary: str) -> ColumnFn:
    """`primary` where it has a value, `secondary` where not."""
    return lambda t: t[primary].combine_first(t[secondary])


def parsed(column: str, pattern: str) -> ColumnFn:
    """The number a regex finds in a Factbook text column."""
    return lambda t: fb_number(t[column], pattern)


def mapped(column: str, fn) -> ColumnFn:
    """A column with `fn` applied to each value."""
    return lambda t: t[column].map(fn)
