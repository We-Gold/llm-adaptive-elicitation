"""Shared helpers for the countries fetch scripts."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

ROOT = Path(__file__).resolve().parents[2]
COUNTRIES_CSV = Path(__file__).with_name("countries.csv")
RAW_DIR = ROOT / "raw_data" / "countries"

# Several sources ask clients to identify themselves.
USER_AGENT = "dl-final-project/0.1 (https://github.com/We-Gold/dl-final-project)"


def make_session() -> requests.Session:
    """A session that identifies itself and retries timeouts / transient errors."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def load_countries() -> list[dict]:
    """The pinned country universe: UN members + observers, keyed by iso3/qid/fips."""
    with open(COUNTRIES_CSV, newline="") as f:
        return list(csv.DictReader(f))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_rows_json(path: Path, meta: dict, rows: list[dict]) -> None:
    """Write {**meta, "rows": rows} with one row per line: small but still diffable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    text = json.dumps({"fetched_at": now_utc(), **meta}, ensure_ascii=False)[:-1]
    path.write_text(f'{text}, "rows": [\n{lines}\n]}}\n')
