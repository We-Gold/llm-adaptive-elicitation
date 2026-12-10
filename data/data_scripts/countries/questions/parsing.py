import math
import re

import pandas as pd

PAIR_SEP = " | "

# Match numbers in Factbook text; the first group is the value
KILOMETERS = r"^([\d,.]+) km"  # "12,002 km"
METERS = r"(-?[\d,.]+) m\b"  # "Mount McKinley 6,190 m (...)"
YEARS = r"^([\d.]+) years"  # "39.5 years (2025 est.)"
LEADING_COUNT = r"^(\d[\d,]*)"  # "26 (13 cultural, ...)", "1,459 (2025)"
PERCENT = r"^(-?[\d.]+)%"  # "4.6% (2024 est.)", "-0.08% (2025 est.)"
PER_1000 = r"^(-?[\d.]+) migrant"  # "-5.31 migrant(s)/1,000 population (2025 est.)"
LITERS = r"^([\d.]+) liters"  # "5.93 liters of pure alcohol (2019 est.)"
SQ_KM = r"^([\d,.]+) sq km"  # "39,960 sq km"
SQ_KM_MILLIONS = r"^([\d.]+) million sq km"  # "1.284 million sq km"
LEADING_AGE = r"^(\d+)(?:-\d+)? years"  # "18 years of age; universal", "18-70 years of age; ..."
UTC_OFFSET = r"UTC\s*([+-]\d+)?(?::(\d+))?"  # "UTC+5:30 (...)", "UTC 0 (...)"

NEGLIGIBLE = "NEGL"  # the Factbook's "negligible", e.g. for water area

# Split Factbook lists ("gold, fish, refined petroleum (2023)") on commas outside parentheses
LIST_SPLIT = r",\s*(?![^()]*\))"
TRAILING_YEAR = r"\s*\((?:19|20)\d\d(?: est\.)?\)\s*$"
TOP_PARTNER = r"^(.+?) \d+%"  # "USA 49%, Nicaragua 8%, ..." -> "USA"


def is_pair(text: object) -> bool:
    """Check whether a value is one of Palestine's "West Bank: ... | Gaza Strip: ..." pairs.

    Where a single value is needed (a number, one flag), pairs parse as missing.
    """
    return isinstance(text, str) and PAIR_SEP in text


def fb_list(text: str) -> list[str]:
    """Split a Factbook list into lowercase items: "Gold, fish, rice (2023)" -> ["gold", "fish", "rice"]."""

    # Give no items for Palestine's split values
    if is_pair(text):
        return []

    # Drop the trailing year before splitting
    text = re.sub(TRAILING_YEAR, "", text)

    return [item.strip().lower() for item in re.split(LIST_SPLIT, text) if item.strip()]


def top_partner(text: str | None) -> str | None:
    """Return the first-listed (largest) trade partner of a Factbook partner list."""

    # Give no partner for missing or split values
    if pd.isna(text) or is_pair(text):
        return None

    match = re.match(TOP_PARTNER, text)

    return match.group(1) if match else None


def fb_number(series: pd.Series, pattern: str) -> pd.Series:
    """Parse the first regex group of each text as a float ("12,002 km" -> 12002), "NEGL" as 0."""

    def parse(text: str | None) -> float | None:
        """Parse one text's number, or return None when it has no single number."""

        # Give no number for missing or split values
        if pd.isna(text) or is_pair(text):
            return None

        # Read negligible amounts as zero
        if text.startswith(NEGLIGIBLE):
            return 0.0

        match = re.search(pattern, text)

        return float(match.group(1).replace(",", "")) if match else None

    return series.map(parse).astype("Float64")


def utc_offset(text: str | None) -> float | None:
    """Parse a capital's UTC offset in hours: "UTC+5:30 (10.5 hours ahead of ...)" -> 5.5; "UTC 0 (...)" -> 0."""

    # Give no offset for missing or split values
    if pd.isna(text) or is_pair(text):
        return None

    match = re.match(UTC_OFFSET, text)

    # Give no offset for text without one
    if not match:
        return None

    # Give the minutes the sign of the hours ("UTC-3:30" -> -3.5)
    hours = int(match.group(1) or 0)

    return hours + math.copysign(int(match.group(2) or 0) / 60, hours)


def flag_description(text: str | None) -> str | None:
    """Extract the "description:" part of the flag field, dropping its meaning / history notes."""

    # Give no description for missing or split values
    if pd.isna(text) or is_pair(text):
        return None

    text = re.sub(r"^description:\s*", "", text)

    return re.split(r"\s+(?:meaning|history|note):", text)[0]


def fb_memberships(text: str | None) -> dict[str, str | None] | None:
    """Parse organisation participation into {name: qualifier}.

    "EU, OAS (observer)" -> {"EU": None, "OAS": "observer"}.
    """

    # Give no memberships for missing values
    if pd.isna(text):
        return None

    memberships = {}

    # Record each organisation with its qualifier, splitting on commas outside parentheses
    for item in re.split(LIST_SPLIT, text):
        match = re.match(r"^(.*?)\s*(?:\((.*)\))?$", item.strip())
        memberships.setdefault(match.group(1), match.group(2))

    return memberships
