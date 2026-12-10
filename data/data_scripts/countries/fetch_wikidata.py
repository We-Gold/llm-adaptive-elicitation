import argparse
import time
from typing import NamedTuple

import requests

from common import USER_AGENT, WIKIDATA_DIR, WIKIDATA_FLAG_COLORS, load_countries
from qbank.fetch import RETRIES, RETRY_STATUSES, write_rows_json

ENDPOINT = "https://query.wikidata.org/sparql"
ENTITY_PREFIX = "http://www.wikidata.org/entity/"
QUERY_TIMEOUT = 180  # seconds; large property queries are slow
PAUSE = 1  # seconds between queries, to be polite to the public endpoint
FIRST_BACKOFF_EXPONENT = 2  # wait 2^2 = 4 s after the first failure, doubling after that

# Map each property id to (short name, value kind). Fetch English labels for "item" values and units for
# "quantity" values
PROPERTIES = {
    "P31": ("instance_of", "item"),
    "P30": ("continent", "item"),
    "P361": ("part_of", "item"),
    "P706": ("located_on_terrain_feature", "item"),
    "P206": ("located_next_to_water", "item"),
    "P47": ("shares_border_with", "item"),
    "P36": ("capital", "item"),
    "P37": ("official_language", "item"),
    "P2936": ("language_used", "item"),
    "P38": ("currency", "item"),
    "P122": ("form_of_government", "item"),
    "P3075": ("official_religion", "item"),
    "P463": ("member_of", "item"),
    "P1622": ("driving_side", "item"),
    "P2853": ("electrical_plug_type", "item"),
    "P421": ("time_zone", "item"),
    "P610": ("highest_point", "item"),
    "P1589": ("lowest_point", "item"),
    "P2046": ("area", "quantity"),
    "P1082": ("population", "quantity"),
    # Derive GDP per capita from nominal GDP / population, since P2132 is only set on a handful of countries
    "P2131": ("nominal_gdp", "quantity"),
    "P1081": ("human_development_index", "quantity"),
    "P2250": ("life_expectancy", "quantity"),
    "P2884": ("mains_voltage", "quantity"),
    "P625": ("coordinate_location", "literal"),
    "P571": ("inception", "literal"),
    "P474": ("calling_code", "literal"),
    "P78": ("top_level_domain", "item"),
    "P297": ("iso2", "literal"),
}

# Constrain ?value for properties that are too broad otherwise
VALUE_FILTERS = {
    # Keep only major languages (those with an ISO 639-1 code): "language used" lists thousands of minor ones
    # (PNG alone has ~800), which times out the endpoint. Use FILTER EXISTS, since a plain triple pattern
    # makes the planner time out
    "P2936": "FILTER EXISTS { ?value wdt:P218 [] . }",
}

# Fetch these extra qualifiers (variable name -> qualifier property), with labels
EXTRA_QUALIFIERS = {
    # Fetch the qualifiers that mark official languages as regional ("applies to part": Crimea, Wales, ...)
    # or as recognised minority languages ("object has role")
    "P37": {"appliesToPart": "P518", "role": "P3831"},
}


class QueryJob(NamedTuple):
    """One SPARQL query and the raw file name its rows are saved under."""

    name: str
    query: str


def property_query(pid: str, kind: str, qids: list[str]) -> str:
    """Build the SPARQL query for every statement of one property, with rank, dates and extra qualifiers."""

    values = " ".join(f"wd:{qid}" for qid in qids)

    unit = ""

    # Fetch the unit of quantity properties
    if kind == "quantity":
        unit = f"OPTIONAL {{ ?st psv:{pid}/wikibase:quantityUnit ?unit . }}"

    extra = EXTRA_QUALIFIERS.get(pid, {})
    extra_vars = "".join(f" ?{var} ?{var}Label" for var in extra)
    extra_patterns = "\n  ".join(f"OPTIONAL {{ ?st pq:{qualifier} ?{var} . }}" for var, qualifier in extra.items())

    return f"""
SELECT ?country ?value ?valueLabel ?unit ?unitLabel ?rank ?start ?end ?pointInTime{extra_vars} WHERE {{
  VALUES ?country {{ {values} }}
  ?country p:{pid} ?st .
  ?st ps:{pid} ?value ; wikibase:rank ?rank .
  {VALUE_FILTERS.get(pid, "")}
  {unit}
  OPTIONAL {{ ?st pq:P580 ?start . }}
  OPTIONAL {{ ?st pq:P582 ?end . }}
  OPTIONAL {{ ?st pq:P585 ?pointInTime . }}
  {extra_patterns}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""


def flag_colors_query(qids: list[str]) -> str:
    """Build the SPARQL query for flag colours, which live on the flag item (P163), not on the country."""

    values = " ".join(f"wd:{qid}" for qid in qids)

    return f"""
SELECT ?country ?flag ?flagLabel ?value ?valueLabel WHERE {{
  VALUES ?country {{ {values} }}
  ?country wdt:P163 ?flag .
  OPTIONAL {{ ?flag wdt:P462 ?value . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""


def run_query(session: requests.Session, query: str, retries: int = RETRIES) -> dict:
    """Run a SPARQL query, retrying rate limits, server errors and truncated responses."""

    # Retry the query until it succeeds or runs out of attempts
    for attempt in range(retries):
        response = session.get(ENDPOINT, params={"query": query, "format": "json"}, timeout=QUERY_TIMEOUT)

        # Return the rows on success, and fail at once on errors that retrying won't fix
        if response.status_code == requests.codes.ok:
            try:
                return response.json()
            except requests.JSONDecodeError:
                # Retry truncated JSON, which a server-side timeout mid-stream produces
                print("    truncated response")
        elif response.status_code not in RETRY_STATUSES:
            response.raise_for_status()

        # Wait as the server asks, or back off exponentially
        if attempt < retries - 1:
            backoff = 2 ** (attempt + FIRST_BACKOFF_EXPONENT)
            wait = int(response.headers.get("Retry-After", backoff))
            print(f"    HTTP {response.status_code}, retrying in {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"query failed after {retries} attempts")


def simplify(result: dict) -> list[dict]:
    """Flatten SPARQL JSON bindings to {var: value}, shortening entity URIs to ids."""

    rows = []

    # Flatten each binding into a row
    for binding in result["results"]["bindings"]:
        row = {}

        # Keep each variable's value
        for var, cell in binding.items():
            value = cell["value"]

            # Shorten entity URIs to their ids
            if cell["type"] == "uri" and value.startswith(ENTITY_PREFIX):
                value = value.removeprefix(ENTITY_PREFIX)

            row[var] = value

        rows.append(row)

    return rows


def build_jobs(qids: list[str], only: list[str] | None) -> list[QueryJob]:
    """Build one query per property plus flag colours, keeping only those named in `only` if given."""

    jobs = [
        QueryJob(f"{pid}_{name}", property_query(pid, kind, qids))
        for pid, (name, kind) in PROPERTIES.items()
        if not only or pid in only
    ]

    # Add the flag-colours query unless `only` leaves it out
    if not only or WIKIDATA_FLAG_COLORS in only:
        jobs.append(QueryJob(WIKIDATA_FLAG_COLORS, flag_colors_query(qids)))

    return jobs


def main() -> None:
    """Fetch raw country attributes from Wikidata, one SPARQL query per property, and save each response.

    Every statement is kept along with its rank and start/end/point-in-time
    qualifiers, so choosing current values (latest population, active
    memberships, ...) is left to processing.
    """

    # Parse which properties to fetch
    parser = argparse.ArgumentParser(description="Fetch raw country attributes from Wikidata.")
    parser.add_argument("--only", nargs="+", metavar="PID",
                        help=f"fetch only these properties (or '{WIKIDATA_FLAG_COLORS}')")
    args = parser.parse_args()

    # Build the queries for the pinned countries
    qids = [country["qid"] for country in load_countries()]
    jobs = build_jobs(qids, args.only)

    # Run each query and save its rows unchanged, with a plain session since run_query does its own
    # retrying (including truncated responses)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    # Fetch and save each query in turn, pausing between them
    for name, query in jobs:
        print(f"fetching {name} ...")
        rows = simplify(run_query(session, query))
        covered = {row["country"] for row in rows if "value" in row}
        print(f"    {len(rows)} rows, {len(covered)}/{len(qids)} countries have a value")
        write_rows_json(WIKIDATA_DIR / f"{name}.json", {"endpoint": ENDPOINT, "query": query}, rows)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
