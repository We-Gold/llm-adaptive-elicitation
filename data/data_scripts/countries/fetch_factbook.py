import json
import time

import requests

from common import FACTBOOK_DIR, load_countries, make_session
from qbank.fetch import REQUEST_TIMEOUT, now_utc

REPO = "factbook/factbook.json"
BRANCH = "master"
PAUSE = 0.1  # seconds between file downloads


def latest_commit(session: requests.Session) -> str:
    """Return the sha of the mirror's latest commit, so the whole snapshot comes from one commit."""

    response = session.get(f"https://api.github.com/repos/{REPO}/commits/{BRANCH}", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    return response.json()["sha"]


def entry_paths(session: requests.Session, commit: str) -> dict[str, str]:
    """List the country entry files at a commit as {code: path}, e.g. "sz" -> "europe/sz.json".

    Skips meta/ and the top-level docs.
    """

    response = session.get(f"https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1",
                           timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    return {
        path.split("/")[1].removesuffix(".json"): path
        for path in (item["path"] for item in response.json()["tree"])
        if path.count("/") == 1 and path.endswith(".json") and not path.startswith("meta/")
    }


def download_entries(session: requests.Session, commit: str, paths: dict[str, str]) -> list[dict]:
    """Download and save each country's entry unchanged (two for Palestine), returning an index of the files."""

    FACTBOOK_DIR.mkdir(parents=True, exist_ok=True)
    index = []

    # Download the entry files of every country, one or more per country
    for country in load_countries():
        for code in country["fips"].split():
            # Request the file at the pinned commit
            path = paths[code]
            response = session.get(f"https://raw.githubusercontent.com/{REPO}/{commit}/{path}",
                                   timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            # Fail loudly on a bad download, then save the bytes as they came
            json.loads(response.content)
            (FACTBOOK_DIR / f"{code}.json").write_bytes(response.content)
            index.append({"iso3": country["iso3"], "fips": code, "path": path})
            time.sleep(PAUSE)

    return index


def main() -> None:
    """Fetch CIA World Factbook entries from the factbook/factbook.json mirror and save them unchanged.

    Downloads one JSON file per country (named by its FIPS/GEC code, the fips
    column of the country list) at a pinned commit of the repo. Palestine maps
    to two entries, West Bank (we) and Gaza Strip (gz).
    """

    session = make_session()

    # Pin everything to one commit and list its entry files
    commit = latest_commit(session)
    paths = entry_paths(session, commit)
    print(f"commit {commit[:10]}, {len(paths)} factbook entries")

    # Download each country's entry
    index = download_entries(session, commit, paths)
    print(f"saved {len(index)} entries")

    # Record which commit and files the snapshot came from
    meta = {"fetched_at": now_utc(), "repo": REPO, "commit": commit, "entries": index}
    (FACTBOOK_DIR / "_index.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
