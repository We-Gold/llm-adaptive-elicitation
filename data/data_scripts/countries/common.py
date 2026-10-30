"""Paths and helpers shared by the countries scripts."""

import csv

import requests

from qbank import fetch
from qbank.paths import DatasetPaths

PATHS = DatasetPaths("countries")
RAW_DIR = PATHS.raw
CURATED_DIR = PATHS.curated
PROCESSED_DIR = PATHS.processed
COUNTRIES_CSV = CURATED_DIR / "country_list.csv"  # the pinned country universe

# Several sources ask clients to identify themselves.
USER_AGENT = "dl-final-project/0.1 (https://github.com/We-Gold/dl-final-project)"


def make_session() -> requests.Session:
    return fetch.make_session(USER_AGENT)


def load_countries() -> list[dict]:
    """The pinned country universe: UN members + observers, keyed by iso3/qid/fips."""
    with open(COUNTRIES_CSV, newline="") as f:
        return list(csv.DictReader(f))
