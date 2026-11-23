from collections.abc import Callable

import pandas as pd

from qbank.bank import QuestionBank

from .parsing import fb_number

# Name the sources as questions.csv shows them
WIKIDATA = "Wikidata"
WORLD_BANK = "World Bank"
FACTBOOK = "CIA Factbook"
UN_M49 = "UN M49"
WB_OR_WD = f"{WORLD_BANK} ({WIKIDATA} fallback)"

ColumnFn = Callable[[pd.DataFrame], pd.Series]  # computes a column from the feature table
AnswerFn = Callable[[QuestionBank], pd.Series]  # computes a question's answers from the bank


def fallback(primary: str, secondary: str) -> ColumnFn:
    """Build a column function that takes `primary` where it has a value and `secondary` where not."""
    return lambda table: table[primary].combine_first(table[secondary])


def parsed(column: str, pattern: str) -> ColumnFn:
    """Build a column function that parses the number a regex finds in a Factbook text column."""
    return lambda table: fb_number(table[column], pattern)


def mapped(column: str, fn: Callable) -> ColumnFn:
    """Build a column function that applies `fn` to each value of a column."""
    return lambda table: table[column].map(fn)
