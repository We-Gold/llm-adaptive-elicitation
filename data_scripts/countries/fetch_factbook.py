"""Fetch CIA World Factbook entries from the factbook/factbook.json mirror.

Downloads one JSON file per country (named by FIPS/GEC code, see the fips
column of countries.csv) at a pinned commit of the repo, and saves them
unchanged under raw_data/countries/factbook/. Palestine maps to two entries,
West Bank (we) and Gaza Strip (gz).

Usage: uv run data_scripts/countries/fetch_factbook.py
"""

import json
import time

from common import RAW_DIR, make_session, load_countries, now_utc

OUT_DIR = RAW_DIR / "factbook"
REPO = "factbook/factbook.json"
BRANCH = "master"


def main() -> None:
    session = make_session()

    # Pin everything to one commit so the snapshot is consistent.
    resp = session.get(f"https://api.github.com/repos/{REPO}/commits/{BRANCH}", timeout=60)
    resp.raise_for_status()
    sha = resp.json()["sha"]
    resp = session.get(f"https://api.github.com/repos/{REPO}/git/trees/{sha}?recursive=1", timeout=60)
    resp.raise_for_status()
    # e.g. "europe/sz.json" -> "sz"; skips meta/ and the top-level docs
    paths = {
        p.split("/")[1].removesuffix(".json"): p
        for p in (item["path"] for item in resp.json()["tree"])
        if p.count("/") == 1 and p.endswith(".json") and not p.startswith("meta/")
    }
    print(f"commit {sha[:10]}, {len(paths)} factbook entries")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = []
    for country in load_countries():
        for code in country["fips"].split():
            path = paths[code]
            resp = session.get(f"https://raw.githubusercontent.com/{REPO}/{sha}/{path}", timeout=60)
            resp.raise_for_status()
            json.loads(resp.content)  # fail loudly on a bad download
            (OUT_DIR / f"{code}.json").write_bytes(resp.content)
            index.append({"iso3": country["iso3"], "fips": code, "path": path})
            time.sleep(0.1)
    print(f"saved {len(index)} entries")

    meta = {"fetched_at": now_utc(), "repo": REPO, "commit": sha, "entries": index}
    (OUT_DIR / "_index.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
