"""Helpers for fetch scripts: a polite HTTP session and raw-file writing."""

import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

REQUEST_TIMEOUT = 60  # seconds
RETRIES = 5
RETRY_BACKOFF = 2  # seconds, doubled on each retry
RETRY_STATUSES = (429, 500, 502, 503, 504)  # rate limited or transient server errors


def make_session(user_agent: str) -> requests.Session:
    """A session that identifies itself and retries timeouts / transient errors."""
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    retry = Retry(total=RETRIES, backoff_factor=RETRY_BACKOFF, status_forcelist=RETRY_STATUSES)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_rows_json(path: Path, meta: dict, rows: list[dict]) -> None:
    """Write {fetched_at, **meta, "rows": rows} with one row per line: small but still diffable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    text = json.dumps({"fetched_at": now_utc(), **meta}, ensure_ascii=False)[:-1]
    path.write_text(f'{text}, "rows": [\n{lines}\n]}}\n')
