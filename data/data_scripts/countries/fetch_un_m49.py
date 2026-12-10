import csv
import html
import re
from typing import NamedTuple

from common import M49_CSV, UN_M49_DIR, make_session
from qbank.fetch import REQUEST_TIMEOUT, now_utc

URL = "https://unstats.un.org/unsd/methodology/m49/overview/"


class M49Table(NamedTuple):
    """The English M49 table: its column names and one list of cells per country or area."""

    header: list[str]
    rows: list[list[str]]


def cells(row_html: str) -> list[str]:
    """Extract the plain-text cells of one HTML table row."""
    return [
        html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
        for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.S)
    ]


def parse_table(page: str) -> M49Table:
    """Parse the page's English M49 table, checking that every row matches the header."""

    # Cut out the English table and split it into rows of cells
    start = page.index('id = "downloadTableEN"')
    table = page[start : page.index("</table>", start)]
    header, *rows = [cells(row) for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)]

    # Check that the table has the expected shape
    assert "ISO-alpha3 Code" in header, header
    assert all(len(row) == len(header) for row in rows)

    return M49Table(header, rows)


def main() -> None:
    """Fetch the UN M49 standard country/region classification and save it as CSV.

    The UN Statistics Division publishes M49 as an HTML table (the page's CSV
    button builds the file client-side from it). This saves the English table
    as CSV: region, sub-region, intermediate region, ISO codes, and the
    LDC / LLDC / SIDS / developed flags.
    """
    # Download the overview page and parse its English table

    response = make_session().get(URL, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    header, rows = parse_table(response.text)

    # Save the table as CSV, recording where and when it came from
    UN_M49_DIR.mkdir(parents=True, exist_ok=True)
    with open(UN_M49_DIR / M49_CSV, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

    (UN_M49_DIR / "SOURCE.txt").write_text(f"{URL}\nfetched_at: {now_utc()}\n")
    print(f"saved {len(rows)} countries/areas")


if __name__ == "__main__":
    main()
