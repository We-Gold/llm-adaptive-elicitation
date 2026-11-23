import csv

import requests

from qbank import fetch
from qbank.paths import DatasetPaths

PATHS = DatasetPaths("countries")
RAW_DIR = PATHS.raw
CURATED_DIR = PATHS.curated
PROCESSED_DIR = PATHS.processed
COUNTRIES_CSV = CURATED_DIR / "country_list.csv"  # the pinned country universe
FEATURES_CSV = "countries.csv"  # the processed feature table, one row per country

# Keep each source's raw downloads in its own folder, written by the fetch scripts and read by features/
FACTBOOK_DIR = RAW_DIR / "factbook"
UN_M49_DIR = RAW_DIR / "un_m49"
WIKIDATA_DIR = RAW_DIR / "wikidata"
WORLDBANK_DIR = RAW_DIR / "worldbank"
M49_CSV = "m49.csv"
WORLDBANK_METADATA = "countries"  # every other World Bank file is one indicator
WIKIDATA_FLAG_COLORS = "flag_colors"  # every other Wikidata file is one property

# Identify the project to sources that ask clients to identify themselves
USER_AGENT = "dl-final-project/0.1 (https://github.com/We-Gold/dl-final-project)"


def make_session() -> requests.Session:
    """Create an HTTP session with the project's user agent and automatic retries."""
    return fetch.make_session(USER_AGENT)


def load_countries() -> list[dict]:
    """Load the pinned country universe (UN members + observers) as rows keyed by iso3/qid/fips."""
    with open(COUNTRIES_CSV, newline="") as file:
        return list(csv.DictReader(file))
