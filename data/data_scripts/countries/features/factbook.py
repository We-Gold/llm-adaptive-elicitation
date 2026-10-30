"""CIA World Factbook features (fb_ columns), from data/raw_data/countries/factbook/.

Each Factbook file is nested as section > field > (sub-field) > text. Fields
become fb_<field> columns and sub-fields fb_<field>__<sub-field>, with HTML
stripped. Year series ("Exports 2024", "Exports 2023") keep the latest year.
"""

import html
import json
import re

import pandas as pd

from common import RAW_DIR, load_countries
from qbank.bank import slug
from qbank.features import Source

FB_DIR = RAW_DIR / "factbook"

# Long prose or out-of-scope fields; everything else is kept.
SKIP_SECTIONS = {"Terrorism", "Military and Security"}
SKIP_FIELDS = {
    "Background", "Map references", "Constitution", "Executive branch",
    "Legislative branch", "Legislative branch - lower chamber",
    "Legislative branch - upper chamber", "Judicial branch", "Political parties",
    "Diplomatic representation in the US", "Diplomatic representation from the US",
    "Economic overview", "Broadcast media", "International environmental agreements",
}

# Columns present for fewer countries than this are dropped.
MIN_COVERAGE = 100

YEAR_KEY = re.compile(r"^(.*\D)\s*((?:19|20)\d\d)$")
SPLIT_ENTRY_NAMES = {"we": "West Bank", "gz": "Gaza Strip"}


def clean_text(value) -> str:
    """Plain text of a Factbook value, without HTML or notes."""
    if isinstance(value, dict):
        value = value.get("text", " ".join(clean_text(v) for k, v in value.items() if k != "note"))
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value)))
    return re.sub(r"\s+", " ", text).strip()


def field_columns(field: str, value, desc: str) -> dict[str, tuple[str, str]]:
    """The {column: (text, description)} entries for one Factbook field."""
    base = f"fb_{slug(field)}"

    # A plain field: one column.
    if not isinstance(value, dict) or set(value) <= {"text", "note"}:
        return {base: (clean_text(value), desc)}

    out = {}
    subs = {k: v for k, v in value.items() if k != "note"}

    # A year series collapses to its latest year, in the field's own column.
    years = {m.group(2): k for k in subs if (m := YEAR_KEY.match(k))}
    if years:
        out[base] = (clean_text(subs[years[max(years)]]), desc + " (latest year)")

    # Every other sub-field gets its own column. Some entries nest the main
    # value under the field's own name (Languages > Languages); that one goes
    # to the field's column.
    for sub, sub_value in subs.items():
        if sub in years.values():
            continue
        col = base if slug(sub) == slug(field) else f"{base}__{slug(sub)}"
        out[col] = (clean_text(sub_value), desc if col == base else f"{desc} > {sub.strip()}")
    return out


def factbook_entry(entry: dict) -> dict[str, tuple[str, str]]:
    """Flatten one Factbook file to {column: (text, description)}."""
    out = {}
    for section, fields in entry.items():
        if section in SKIP_SECTIONS:
            continue
        for field, value in fields.items():
            if field in SKIP_FIELDS:
                continue

            # Some fields repeat in several sections (Climate); keep the first.
            base = f"fb_{slug(field)}"
            if base in out or any(k.startswith(base + "__") for k in out):
                continue
            out |= field_columns(field, value, f"Factbook: {section} > {field}")

    return {k: v for k, v in out.items() if v[0]}


def merge_entries(parts: dict[str, dict]) -> dict:
    """Combine split entries (Palestine = West Bank + Gaza Strip) column by column.

    Identical values are kept once; different ones become
    "West Bank: ... | Gaza Strip: ...".
    """
    merged = {}
    for col in {c for p in parts.values() for c in p}:
        vals = {code: p[col] for code, p in parts.items() if col in p}
        texts = {text for text, _ in vals.values()}
        if len(texts) == 1:
            value = texts.pop()
        else:
            value = " | ".join(f"{SPLIT_ENTRY_NAMES.get(code, code)}: {text}" for code, (text, _) in vals.items())
        merged[col] = (value, next(iter(vals.values()))[1])
    return merged


class FactbookSource(Source):
    prefix = "fb_"
    key = "iso3"

    def load(self) -> tuple[pd.DataFrame, dict]:
        rows, descriptions = {}, {}

        # One flattened entry per country (merging Palestine's two files).
        for country in load_countries():
            parts = {
                code: factbook_entry(json.loads((FB_DIR / f"{code}.json").read_text()))
                for code in country["fips"].split()
            }
            entry = next(iter(parts.values())) if len(parts) == 1 else merge_entries(parts)
            rows[country["iso3"]] = {col: text for col, (text, _) in entry.items()}
            for col, (_, desc) in entry.items():
                descriptions.setdefault(col, desc)

        # Keep columns that enough countries have, in alphabetical order.
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.loc[:, df.notna().sum() >= MIN_COVERAGE]
        df = df[sorted(df.columns)]
        df.index.name = "iso3"
        return df, {c: descriptions[c] for c in df.columns}
