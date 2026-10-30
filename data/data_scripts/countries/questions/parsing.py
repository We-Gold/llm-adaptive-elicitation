"""Parsers for CIA Factbook text fields.

Palestine's Factbook values are "West Bank: ... | Gaza Strip: ..." pairs.
Where a single value is needed (a number, one flag), they parse as missing.
"""

import math
import re

import pandas as pd

PAIR_SEP = " | "

# Number patterns; the first group is the value.
KILOMETERS = r"^([\d,.]+) km"  # "12,002 km"
METERS = r"(-?[\d,.]+) m\b"  # "Mount McKinley 6,190 m (...)"
YEARS = r"^([\d.]+) years"  # "39.5 years (2025 est.)"
LEADING_COUNT = r"^(\d+)"  # "26 (13 cultural, ...)"
UTC_OFFSET = r"UTC\s*([+-]\d+)?(?::(\d+))?"  # "UTC+5:30 (...)", "UTC 0 (...)"


def is_pair(text) -> bool:
    return isinstance(text, str) and PAIR_SEP in text


def fb_number(series: pd.Series, pattern: str) -> pd.Series:
    """The first regex group in each text, as a float ("12,002 km" -> 12002)."""
    def parse(text):
        if pd.isna(text) or is_pair(text):
            return None
        m = re.search(pattern, text)
        return float(m.group(1).replace(",", "")) if m else None

    return series.map(parse).astype("Float64")


def utc_offset(text) -> float | None:
    """ "UTC+5:30 (10.5 hours ahead of ...)" -> 5.5; "UTC 0 (...)" -> 0."""
    if pd.isna(text) or is_pair(text):
        return None
    m = re.match(UTC_OFFSET, text)
    if not m:
        return None
    hours = int(m.group(1) or 0)
    return hours + math.copysign(int(m.group(2) or 0) / 60, hours)


def flag_description(text) -> str | None:
    """The "description:" part of the flag field, without its meaning / history notes."""
    if pd.isna(text) or is_pair(text):
        return None
    text = re.sub(r"^description:\s*", "", text)
    return re.split(r"\s+(?:meaning|history|note):", text)[0]


def fb_memberships(text) -> dict[str, str | None] | None:
    """ "EU, NATO, OAS (observer), ..." -> {"EU": None, "NATO": None, "OAS": "observer", ...}."""
    if pd.isna(text):
        return None
    out = {}
    # Split on commas outside parentheses, then peel off the "(qualifier)".
    for item in re.split(r",\s*(?![^()]*\))", text):
        m = re.match(r"^(.*?)\s*(?:\((.*)\))?$", item.strip())
        out.setdefault(m.group(1), m.group(2))
    return out
