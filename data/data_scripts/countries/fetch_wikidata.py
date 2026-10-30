"""Fetch raw country attributes from Wikidata for the 20 questions dataset.

Runs one SPARQL query per property against the 195 countries pinned in
data/curated_data/countries/country_list.csv (UN members + the two observer states) and saves each raw
response under data/raw_data/countries/wikidata/. Every statement is kept along
with its rank and start/end/point-in-time qualifiers, so choosing current
values (latest population, active memberships, ...) is left to processing.

Usage: uv run data/data_scripts/countries/fetch_wikidata.py [--only P30 P206 ...]
"""

import argparse
import time

import requests

from common import RAW_DIR, USER_AGENT, load_countries
from qbank.fetch import RETRIES, RETRY_STATUSES, write_rows_json

OUT_DIR = RAW_DIR / "wikidata"
ENDPOINT = "https://query.wikidata.org/sparql"
ENTITY_PREFIX = "http://www.wikidata.org/entity/"
QUERY_TIMEOUT = 180  # seconds; large property queries are slow
PAUSE = 1  # seconds between queries, to be polite to the public endpoint

# property id -> (short name, value kind). "item" values get English labels,
# "quantity" values also get their unit.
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
    # GDP per capita (P2132) is only set on a handful of countries; derive it
    # from nominal GDP / population instead.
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

# Extra constraints on ?value for properties that are too broad otherwise.
VALUE_FILTERS = {
    # "Language used" lists thousands of minor languages (PNG alone has ~800),
    # which times out the endpoint. Keep only major languages, i.e. those with
    # an ISO 639-1 two-letter code.
    # (As a FILTER EXISTS; a plain triple pattern makes the planner time out.)
    "P2936": "FILTER EXISTS { ?value wdt:P218 [] . }",
}

# Extra qualifiers to fetch (variable name -> qualifier property), with labels.
EXTRA_QUALIFIERS = {
    # Official languages include regional ones ("applies to part": Crimea,
    # Wales, ...) and recognised minority languages ("object has role").
    "P37": {"appliesToPart": "P518", "role": "P3831"},
}


def property_query(pid: str, kind: str, qids: list[str]) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    unit = ""
    if kind == "quantity":
        unit = f"OPTIONAL {{ ?st psv:{pid}/wikibase:quantityUnit ?unit . }}"
    extra = EXTRA_QUALIFIERS.get(pid, {})
    extra_vars = "".join(f" ?{var} ?{var}Label" for var in extra)
    extra_patterns = "\n  ".join(f"OPTIONAL {{ ?st pq:{q} ?{var} . }}" for var, q in extra.items())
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
    # Flag colours live on the flag item (P163), not on the country itself.
    values = " ".join(f"wd:{q}" for q in qids)
    return f"""
SELECT ?country ?flag ?flagLabel ?value ?valueLabel WHERE {{
  VALUES ?country {{ {values} }}
  ?country wdt:P163 ?flag .
  OPTIONAL {{ ?flag wdt:P462 ?value . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""


def run_query(session: requests.Session, query: str, retries: int = RETRIES) -> dict:
    """Run a SPARQL query, retrying rate limits, server errors and truncated responses."""
    for attempt in range(retries):
        resp = session.get(ENDPOINT, params={"query": query, "format": "json"}, timeout=QUERY_TIMEOUT)
        if resp.status_code == requests.codes.ok:
            try:
                return resp.json()
            except requests.JSONDecodeError:
                # A server-side timeout mid-stream yields truncated JSON.
                print("    truncated response")
        elif resp.status_code not in RETRY_STATUSES:
            resp.raise_for_status()

        # Wait as the server asks, or back off exponentially.
        if attempt < retries - 1:
            wait = int(resp.headers.get("Retry-After", 2 ** (attempt + 2)))
            print(f"    HTTP {resp.status_code}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"query failed after {retries} attempts")


def simplify(result: dict) -> list[dict]:
    """Flatten SPARQL JSON bindings to {var: value}, shortening entity URIs to ids."""
    rows = []
    for binding in result["results"]["bindings"]:
        row = {}
        for var, cell in binding.items():
            value = cell["value"]
            if cell["type"] == "uri" and value.startswith(ENTITY_PREFIX):
                value = value.removeprefix(ENTITY_PREFIX)
            row[var] = value
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="PID", help="fetch only these properties (or 'flag_colors')")
    args = parser.parse_args()

    countries = load_countries()
    qids = [c["qid"] for c in countries]

    # One query per property (or only those given with --only), plus flag colours.
    jobs = [
        (f"{pid}_{name}", property_query(pid, kind, qids))
        for pid, (name, kind) in PROPERTIES.items()
        if not args.only or pid in args.only
    ]
    if not args.only or "flag_colors" in args.only:
        jobs.append(("flag_colors", flag_colors_query(qids)))

    # Run each query and save its rows unchanged.
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for name, query in jobs:
        print(f"fetching {name} ...")
        rows = simplify(run_query(session, query))
        covered = {r["country"] for r in rows if "value" in r}
        print(f"    {len(rows)} rows, {len(covered)}/{len(qids)} countries have a value")
        write_rows_json(OUT_DIR / f"{name}.json", {"endpoint": ENDPOINT, "query": query}, rows)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
