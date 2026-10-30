"""Wikidata features (wd_ columns), from data/raw_data/countries/wikidata/.

Each raw file holds every statement of one property, with its rank and
qualifiers. Only current statements are used: deprecated ones and ones with a
past end date are dropped. Multi-valued features are joined with "; ".
"""

import json
import re
from datetime import datetime, timezone

import pandas as pd

from common import RAW_DIR, load_countries
from qbank.features import Source

SEP = "; "
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# Properties with special handling.
GDP = "P2131"
COORDINATES = "P625"
INCEPTION = "P571"
BORDERS = "P47"
OFFICIAL_LANGUAGE = "P37"
FLAG_COLORS_FILE = "flag_colors"  # flag colours come from the flag item, not a country property

# Statement ranks, as suffixes of the wikibase rank URIs.
DEPRECATED = "DeprecatedRank"
PREFERRED = "PreferredRank"

# The "object has role" value of a fully official (not minority) language.
OFFICIAL_ROLE = "official language"

# Properties with one value per country. These use Wikidata's "truthy"
# semantics (preferred-rank statements win over normal-rank ones). Other item
# properties are sets (borders, memberships, ...) that keep every current
# statement, since preferred rank is applied inconsistently there.
SINGLE = {"P36", "P1622", "P610", "P1589", "P571", "P625", "P297"}

# Quantities: the latest value (by point in time) among truthy statements.
QUANTITY = {"P2046", "P1082", "P2131", "P1081", "P2250", "P2884"}

# Nominal GDP is stated in assorted currencies. Keep only USD (or unitless,
# which on Wikidata is in practice USD) so values are comparable.
GDP_UNITS = {"United States dollar", "1"}


def current(rows: list[dict]) -> list[dict]:
    """Drop deprecated statements and those with an end date in the past."""
    return [
        r for r in rows
        if not r["rank"].endswith(DEPRECATED) and not (r.get("end") and r["end"][:len(TODAY)] < TODAY)
    ]


def truthy(rows: list[dict]) -> list[dict]:
    """Preferred-rank statements if there are any, else all of them."""
    preferred = [r for r in rows if r["rank"].endswith(PREFERRED)]
    return preferred or rows


def join_unique(values) -> str | None:
    values = sorted({v for v in values if v})
    return SEP.join(values) if values else None


def labels(rows: list[dict]) -> str | None:
    return join_unique(r.get("valueLabel", r["value"]) for r in rows)


def split_regional_languages(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split official-language statements into (national, regional or minority).

    Languages official only in part of the country (Welsh in Wales) or only as
    recognised minority languages (Finnish in Sweden) are regional. If every
    statement is limited to a part, the parts together cover the country
    (Belgium's language communities), so those stay national.
    """
    def is_minority(r):
        return r.get("roleLabel", OFFICIAL_ROLE) != OFFICIAL_ROLE

    regional = [r for r in rows if r.get("appliesToPart") or is_minority(r)]
    if len(regional) == len(rows):
        regional = [r for r in rows if is_minority(r)]
    return [r for r in rows if r not in regional], regional


def property_features(pid: str, prop: str, rows: list[dict], country_qids: set[str]) -> dict:
    """The feature columns for one property of one country, from its current statements."""
    col = f"wd_{prop}"

    # Numbers: the latest truthy value (GDP only in US dollars).
    if pid in QUANTITY:
        rows = truthy(rows)
        if pid == GDP:
            rows = [r for r in rows if r.get("unitLabel") in GDP_UNITS]
        if not rows:
            return {}
        return {col: float(max(rows, key=lambda r: r.get("pointInTime", ""))["value"])}

    # Coordinates: "Point(lon lat)" into two columns.
    if pid == COORDINATES:
        rows = truthy(rows)
        if not rows:
            return {}
        lon, lat = re.match(r"Point\((\S+) (\S+)\)", rows[0]["value"]).groups()
        return {"wd_latitude": float(lat), "wd_longitude": float(lon)}

    # Inception dates: "1960-01-01T00:00:00Z" -> "1960-01-01".
    if pid == INCEPTION:
        return {col: join_unique(r["value"].split("T")[0] for r in truthy(rows))}

    # Items: labels, after property-specific cleanup.
    if pid in SINGLE:
        rows = truthy(rows)
    if pid == BORDERS:
        # Borders also list organisations (EU, Arab League), seas, sub-regions
        # and historical states: keep only countries in our list.
        rows = [r for r in rows if r["value"] in country_qids]
    if pid == OFFICIAL_LANGUAGE:
        national, regional = split_regional_languages(rows)
        return {col: labels(national), "wd_regional_or_minority_language": labels(regional)}
    return {col: labels(rows)}


def describe(pid: str, prop: str) -> dict[str, str]:
    """Data-dictionary entries for the columns one property produces."""
    if pid == COORDINATES:
        return {c: f"Wikidata: coordinate location ({pid})" for c in ("wd_latitude", "wd_longitude")}
    descriptions = {f"wd_{prop}": f"Wikidata: {prop.replace('_', ' ')} ({pid})"}
    if pid == OFFICIAL_LANGUAGE:
        descriptions["wd_regional_or_minority_language"] = (
            f"Wikidata: official language ({pid}) limited to part of the country or a minority role")
    return descriptions


class WikidataSource(Source):
    prefix = "wd_"
    key = "qid"

    def load(self) -> tuple[pd.DataFrame, dict]:
        features: dict[str, dict] = {}
        descriptions = {}
        country_qids = {c["qid"] for c in load_countries()}

        for path in sorted((RAW_DIR / "wikidata").glob("*.json")):
            # Group the property's statements by country.
            by_country: dict[str, list[dict]] = {}
            for r in json.loads(path.read_text())["rows"]:
                by_country.setdefault(r["country"], []).append(r)

            # Flag colours come from the flag item, with no ranks to filter.
            if path.stem == FLAG_COLORS_FILE:
                descriptions["wd_flag_colors"] = "Wikidata: colours of the flag (P163 -> P462)"
                for qid, rows in by_country.items():
                    features.setdefault(qid, {})["wd_flag_colors"] = join_unique(r.get("valueLabel") for r in rows)
                continue

            # Every other file is one property, named like "P30_continent".
            pid, prop = path.stem.split("_", 1)
            descriptions |= describe(pid, prop)
            for qid, rows in by_country.items():
                features.setdefault(qid, {}).update(property_features(pid, prop, current(rows), country_qids))

        df = pd.DataFrame.from_dict(features, orient="index")
        df.index.name = "qid"
        return df, descriptions
