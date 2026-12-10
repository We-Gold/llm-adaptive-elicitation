import json
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import NamedTuple

import pandas as pd

from common import WIKIDATA_DIR, WIKIDATA_FLAG_COLORS, load_countries
from qbank.bank import SEP
from qbank.features import Source, SourceFeatures

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# Name the properties that get special handling
GDP = "P2131"
COORDINATES = "P625"
INCEPTION = "P571"
BORDERS = "P47"
OFFICIAL_LANGUAGE = "P37"

# Match statement ranks by the suffix of their wikibase rank URI
DEPRECATED = "DeprecatedRank"
PREFERRED = "PreferredRank"

# Treat this "object has role" value as a fully official (not minority) language
OFFICIAL_ROLE = "official language"

# Use Wikidata's "truthy" semantics (preferred-rank statements win over normal-rank ones) for properties
# with one value per country. Other item properties are sets (borders, memberships, ...) that keep every
# current statement, since preferred rank is applied inconsistently there
SINGLE = {"P36", "P1622", "P610", "P1589", "P571", "P625", "P297"}

# Take the latest value (by point in time) among truthy statements for quantities
QUANTITY = {"P2046", "P1082", "P2131", "P1081", "P2250", "P2884"}

# Keep only USD nominal GDP (or unitless, which on Wikidata is in practice USD) so values are comparable
GDP_UNITS = {"United States dollar", "1"}


class LanguageSplit(NamedTuple):
    """Official-language statements split into nationwide ones and regional or minority ones."""

    national: list[dict]
    regional: list[dict]


def current(statements: list[dict]) -> list[dict]:
    """Return the current statements, dropping deprecated ones and those whose end date has passed."""

    def has_ended(statement: dict) -> bool:
        """Check whether the statement has an end date in the past."""

        end = statement.get("end")
        return bool(end) and end[:len(TODAY)] < TODAY

    return [statement for statement in statements
            if not statement["rank"].endswith(DEPRECATED) and not has_ended(statement)]


def truthy(statements: list[dict]) -> list[dict]:
    """Keep the preferred-rank statements if there are any, else return all of them."""

    preferred = [statement for statement in statements if statement["rank"].endswith(PREFERRED)]

    return preferred or statements


def join_unique(values: Iterable[str | None]) -> str | None:
    """Join the distinct non-empty values, sorted, with "; ", and return None if there are none."""

    values = sorted({value for value in values if value})

    return SEP.join(values) if values else None


def labels(statements: list[dict]) -> str | None:
    """Join the statements' value labels (or raw values where unlabelled) into one cell."""
    return join_unique(statement.get("valueLabel", statement["value"]) for statement in statements)


def split_regional_languages(statements: list[dict]) -> LanguageSplit:
    """Split official-language statements into national and regional-or-minority ones.

    Languages official only in part of the country (Welsh in Wales) or only as
    recognised minority languages (Finnish in Sweden) are regional. If every
    statement is limited to a part, the parts together cover the country
    (Belgium's language communities), so those stay national.
    """

    def is_minority(statement: dict) -> bool:
        """Check whether the statement gives the language a role other than fully official."""
        return statement.get("roleLabel", OFFICIAL_ROLE) != OFFICIAL_ROLE

    # Treat languages limited to a part or to a minority role as regional
    regional = [statement for statement in statements if statement.get("appliesToPart") or is_minority(statement)]

    # Keep them national when every statement is limited to a part, since the parts cover the country
    if len(regional) == len(statements):
        regional = [statement for statement in statements if is_minority(statement)]

    national = [statement for statement in statements if statement not in regional]

    return LanguageSplit(national, regional)


def property_features(pid: str, prop: str, statements: list[dict], country_qids: set[str]) -> dict:
    """Turn one property's current statements for one country into its feature columns."""

    column = f"wd_{prop}"

    # Take the latest truthy number (GDP only in US dollars)
    if pid in QUANTITY:
        statements = truthy(statements)

        # Keep GDP only in US dollars
        if pid == GDP:
            statements = [statement for statement in statements if statement.get("unitLabel") in GDP_UNITS]

        # Give no feature when no statement is left
        if not statements:
            return {}

        latest = max(statements, key=lambda statement: statement.get("pointInTime", ""))

        return {column: float(latest["value"])}

    # Split coordinates "Point(lon lat)" into two columns
    if pid == COORDINATES:
        statements = truthy(statements)

        # Give no feature when no statement is left
        if not statements:
            return {}

        lon, lat = re.match(r"Point\((\S+) (\S+)\)", statements[0]["value"]).groups()

        return {"wd_latitude": float(lat), "wd_longitude": float(lon)}

    # Cut inception timestamps to dates: "1960-01-01T00:00:00Z" -> "1960-01-01"
    if pid == INCEPTION:
        return {column: join_unique(statement["value"].split("T")[0] for statement in truthy(statements))}

    # Join item labels, after property-specific cleanup
    if pid in SINGLE:
        statements = truthy(statements)

    # Limit borders to neighbouring countries
    if pid == BORDERS:
        # Keep only countries in our list: borders also list organisations (EU, Arab League), seas,
        # sub-regions and historical states
        statements = [statement for statement in statements if statement["value"] in country_qids]

    # Split official languages into national and regional or minority columns
    if pid == OFFICIAL_LANGUAGE:
        national, regional = split_regional_languages(statements)
        return {column: labels(national), "wd_regional_or_minority_language": labels(regional)}

    return {column: labels(statements)}


def describe(pid: str, prop: str) -> dict[str, str]:
    """Write the data-dictionary descriptions of the columns one property produces."""

    # Describe coordinates as their two columns
    if pid == COORDINATES:
        return {column: f"Wikidata: coordinate location ({pid})" for column in ("wd_latitude", "wd_longitude")}

    descriptions = {f"wd_{prop}": f"Wikidata: {prop.replace('_', ' ')} ({pid})"}

    # Describe the regional or minority language column too
    if pid == OFFICIAL_LANGUAGE:
        descriptions["wd_regional_or_minority_language"] = (
            f"Wikidata: official language ({pid}) limited to part of the country or a minority role")

    return descriptions


class WikidataSource(Source):
    """Wikidata features (wd_ columns), from the raw per-property statement files.

    Each raw file holds every statement of one property, with its rank and
    qualifiers. Only current statements are used: deprecated ones and ones
    with a past end date are dropped. Multi-valued features are joined with "; ".
    """

    prefix = "wd_"
    key = "qid"

    def load(self) -> SourceFeatures:
        """Read the raw statement files and return one row of features per country, keyed by qid."""

        features: dict[str, dict] = {}
        descriptions = {}
        country_qids = {country["qid"] for country in load_countries()}

        # Turn each raw statement file into feature columns
        for path in sorted(WIKIDATA_DIR.glob("*.json")):
            by_country: dict[str, list[dict]] = {}

            # List each country's statements
            for statement in json.loads(path.read_text())["rows"]:
                by_country.setdefault(statement["country"], []).append(statement)

            # Join flag colours directly: they come from the flag item, with no ranks to filter
            if path.stem == WIKIDATA_FLAG_COLORS:
                descriptions["wd_flag_colors"] = "Wikidata: colours of the flag (P163 -> P462)"

                # Join each country's flag colours
                for qid, statements in by_country.items():
                    features.setdefault(qid, {})["wd_flag_colors"] = join_unique(
                        statement.get("valueLabel") for statement in statements)

                continue

            # Read each remaining file as one property, named like "P30_continent"
            pid, prop = path.stem.split("_", 1)
            descriptions |= describe(pid, prop)

            # Add the property's features for each country
            for qid, statements in by_country.items():
                features.setdefault(qid, {}).update(property_features(pid, prop, current(statements), country_qids))

        table = pd.DataFrame.from_dict(features, orient="index")
        table.index.name = "qid"

        return SourceFeatures(table, descriptions)
