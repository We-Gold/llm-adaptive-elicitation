import html
import json
import re
from typing import Any, NamedTuple

import pandas as pd

from common import FACTBOOK_DIR, load_countries
from qbank.bank import slug
from qbank.features import Source, SourceFeatures

# Skip long prose and out-of-scope fields; everything else is kept
SKIP_SECTIONS = {"Terrorism", "Military and Security"}
SKIP_FIELDS = {
    "Background", "Map references", "Constitution", "Executive branch",
    "Legislative branch", "Legislative branch - lower chamber",
    "Legislative branch - upper chamber", "Judicial branch", "Political parties",
    "Diplomatic representation in the US", "Diplomatic representation from the US",
    "Economic overview", "Broadcast media", "International environmental agreements",
}

# Drop columns present for fewer countries than this
MIN_COVERAGE = 100

YEAR_KEY = re.compile(r"^(.*\D)\s*((?:19|20)\d\d)$")
SPLIT_ENTRY_NAMES = {"we": "West Bank", "gz": "Gaza Strip"}


class FieldText(NamedTuple):
    """The cleaned text of one Factbook column for one country, with the column's description."""

    text: str
    description: str


# A flattened Factbook entry: column name -> its text and description
Entry = dict[str, FieldText]


def clean_text(value: Any) -> str:
    """Convert a Factbook value to plain text, dropping HTML tags, notes and extra whitespace."""

    # Join a nested value's sub-texts, unless it carries its own text
    if isinstance(value, dict):
        sub_texts = (clean_text(sub_value) for key, sub_value in value.items() if key != "note")
        value = value.get("text", " ".join(sub_texts))

    # Strip HTML tags and collapse whitespace
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value)))

    return re.sub(r"\s+", " ", text).strip()


def field_columns(field: str, value: Any, description: str) -> Entry:
    """Flatten one Factbook field into its columns: one for the field and one per sub-field."""

    base = f"fb_{slug(field)}"

    # Store a plain field as one column
    if not isinstance(value, dict) or set(value) <= {"text", "note"}:
        return {base: FieldText(clean_text(value), description)}

    columns = {}
    sub_fields = {key: sub_value for key, sub_value in value.items() if key != "note"}

    # Collapse a year series to its latest year, in the field's own column
    years = {match.group(2): key for key in sub_fields if (match := YEAR_KEY.match(key))}

    # Store the latest year's value when the field is a year series
    if years:
        columns[base] = FieldText(clean_text(sub_fields[years[max(years)]]), description + " (latest year)")

    # Give every other sub-field its own column, except a sub-field named like the field itself
    # (Languages > Languages), which holds the main value and goes to the field's column
    for sub_field, sub_value in sub_fields.items():
        # Skip the year keys, already collapsed into the field's column
        if sub_field in years.values():
            continue

        column = base if slug(sub_field) == slug(field) else f"{base}__{slug(sub_field)}"
        column_description = description if column == base else f"{description} > {sub_field.strip()}"
        columns[column] = FieldText(clean_text(sub_value), column_description)

    return columns


def factbook_entry(entry: dict) -> Entry:
    """Flatten one Factbook file into its non-empty columns, skipping out-of-scope sections and fields."""

    columns = {}

    # Collect the columns of every in-scope section
    for section, fields in entry.items():
        # Skip sections out of scope
        if section in SKIP_SECTIONS:
            continue

        # Add the columns of each field in scope
        for field, value in fields.items():
            # Skip fields out of scope
            if field in SKIP_FIELDS:
                continue

            # Keep only the first copy of fields that repeat in several sections (Climate)
            base = f"fb_{slug(field)}"

            # Skip a field already added from an earlier section
            if base in columns or any(column.startswith(base + "__") for column in columns):
                continue

            columns |= field_columns(field, value, f"Factbook: {section} > {field}")

    # Drop columns with empty text
    return {column: cell for column, cell in columns.items() if cell.text}


def merge_entries(parts: dict[str, Entry]) -> Entry:
    """Combine split entries (Palestine = West Bank + Gaza Strip) into one, column by column.

    Identical values are kept once; different ones become
    "West Bank: ... | Gaza Strip: ...".
    """

    merged = {}

    # Merge each column across the parts that have it
    for column in {column for part in parts.values() for column in part}:
        cells_by_code = {code: part[column] for code, part in parts.items() if column in part}
        texts = {cell.text for cell in cells_by_code.values()}

        # Keep a shared value once, or label each part's value
        if len(texts) == 1:
            value = texts.pop()
        else:
            value = " | ".join(f"{SPLIT_ENTRY_NAMES.get(code, code)}: {cell.text}"
                               for code, cell in cells_by_code.items())

        merged[column] = FieldText(value, next(iter(cells_by_code.values())).description)

    return merged


class FactbookSource(Source):
    """CIA World Factbook features (fb_ columns), from the raw Factbook entries.

    Each Factbook file is nested as section > field > (sub-field) > text.
    Fields become fb_<field> columns and sub-fields fb_<field>__<sub-field>,
    with HTML stripped. Year series ("Exports 2024", "Exports 2023") keep the
    latest year.
    """

    prefix = "fb_"
    key = "iso3"

    def load(self) -> SourceFeatures:
        """Read the raw Factbook entries and return their well-covered columns, keyed by iso3."""

        rows, descriptions = {}, {}

        # Flatten one entry per country, merging Palestine's two files
        for country in load_countries():
            parts = {
                code: factbook_entry(json.loads((FACTBOOK_DIR / f"{code}.json").read_text()))
                for code in country["fips"].split()
            }
            entry = next(iter(parts.values())) if len(parts) == 1 else merge_entries(parts)
            rows[country["iso3"]] = {column: cell.text for column, cell in entry.items()}

            # Record each column's description from the first entry that has it
            for column, cell in entry.items():
                descriptions.setdefault(column, cell.description)

        # Keep columns that enough countries have, in alphabetical order
        table = pd.DataFrame.from_dict(rows, orient="index")
        table = table.loc[:, table.notna().sum() >= MIN_COVERAGE]
        table = table[sorted(table.columns)]
        table.index.name = "iso3"

        return SourceFeatures(table, {column: descriptions[column] for column in table.columns})
