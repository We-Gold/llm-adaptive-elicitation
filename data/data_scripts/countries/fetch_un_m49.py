"""Fetch the UN M49 standard country/region classification.

The UN Statistics Division publishes M49 as an HTML table (the page's CSV
button builds the file client-side from it). This saves the English table
as CSV under data/raw_data/countries/un_m49/: region, sub-region, intermediate
region, ISO codes, and the LDC / LLDC / SIDS / developed flags.

Usage: uv run data/data_scripts/countries/fetch_un_m49.py
"""

import csv
import html
import re

from common import RAW_DIR, make_session
from qbank.fetch import REQUEST_TIMEOUT, now_utc

OUT_DIR = RAW_DIR / "un_m49"
URL = "https://unstats.un.org/unsd/methodology/m49/overview/"


def cells(row_html: str) -> list[str]:
    return [
        html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
        for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.S)
    ]


def main() -> None:
    # Download the overview page.
    resp = make_session().get(URL, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    page = resp.text

    # Parse the English table into a header and rows.
    start = page.index('id = "downloadTableEN"')
    table = page[start : page.index("</table>", start)]
    header, *rows = [cells(r) for r in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)]
    assert "ISO-alpha3 Code" in header, header
    assert all(len(r) == len(header) for r in rows)

    # Save as CSV, with where and when it came from.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "m49.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    (OUT_DIR / "SOURCE.txt").write_text(f"{URL}\nfetched_at: {now_utc()}\n")
    print(f"saved {len(rows)} countries/areas")


if __name__ == "__main__":
    main()
