import time

import requests

from common import WORLDBANK_DIR, WORLDBANK_METADATA, make_session
from qbank.fetch import REQUEST_TIMEOUT, write_rows_json

API = "https://api.worldbank.org/v2"
PER_PAGE = 500  # records per API page
PAUSE = 0.5  # seconds between indicator downloads

# Map each indicator code to its short name
INDICATORS = {
    "NY.GDP.MKTP.CD": "gdp_usd",
    "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
    "NY.GDP.PCAP.PP.CD": "gdp_per_capita_ppp",
    "SP.POP.TOTL": "population",
    "AG.SRF.TOTL.K2": "surface_area_km2",
    "AG.LND.TOTL.K2": "land_area_km2",
    "EN.POP.DNST": "population_density",
    "SP.URB.TOTL.IN.ZS": "urban_population_pct",
    "SP.DYN.LE00.IN": "life_expectancy",
    "SP.DYN.TFRT.IN": "fertility_rate",
    "SP.POP.65UP.TO.ZS": "population_65_plus_pct",
    "AG.LND.FRST.ZS": "forest_area_pct",
    "AG.LND.AGRI.ZS": "agricultural_land_pct",
    "IT.NET.USER.ZS": "internet_users_pct",
    "ST.INT.ARVL": "tourist_arrivals",
}

# Map indicators from other World Bank databases to (short name, source id). Fetch Voice and Accountability
# from the Worldwide Governance Indicators (source 3) as a democracy proxy, with its standard error for soft answers
WGI = 3
OTHER_SOURCE_INDICATORS = {
    "GOV_WGI_VA.EST": ("voice_accountability", WGI),
    "GOV_WGI_VA.SE": ("voice_accountability_se", WGI),
}


def get_all_pages(session: requests.Session, url: str, params: dict) -> list[dict]:
    """Walk every page of a paged API call and return all its records (each page is [paging_info, records])."""

    records, page = [], 1

    # Fetch pages until the last one
    while True:
        response = session.get(url, params={**params, "format": "json", "per_page": PER_PAGE, "page": page},
                               timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        # Fail on error responses, which are [{"message": [...]}] rather than a pair
        body = response.json()

        # Fail on a response that holds an error message
        if len(body) < 2:
            raise RuntimeError(f"{url}: {body}")

        info, batch = body
        records.extend(batch or [])

        # Stop after the last page, or move on to the next
        if page >= info["pages"]:
            return records

        page += 1


def fetch_country_metadata(session: requests.Session) -> None:
    """Fetch and save every economy's region, income level, capital and coordinates."""

    print("fetching country metadata ...")
    url = f"{API}/country"

    # Keep each economy's codes, name, region, income level, capital and coordinates
    rows = [
        {
            "iso3": country["id"],
            "iso2": country["iso2Code"],
            "name": country["name"],
            "region": country["region"]["value"],
            "income_level": country["incomeLevel"]["value"],
            "lending_type": country["lendingType"]["value"],
            "capital": country["capitalCity"],
            "longitude": country["longitude"],
            "latitude": country["latitude"],
        }
        for country in get_all_pages(session, url, {})
    ]

    write_rows_json(WORLDBANK_DIR / f"{WORLDBANK_METADATA}.json", {"source": url}, rows)
    print(f"    {len(rows)} economies")


def fetch_indicator(session: requests.Session, code: str, name: str, source: int | None) -> None:
    """Fetch and save one indicator's most recent non-empty value (with its year) per economy."""

    print(f"fetching {code} ({name}) ...")
    url = f"{API}/country/all/indicator/{code}"
    params = {"mrnev": 1}  # mrnev = most recent non-empty value

    # Ask for the indicator's own source database when it has one
    if source is not None:
        params["source"] = source

    # Keep the economies that have a value
    records = get_all_pages(session, url, params)
    rows = [
        {"iso3": record["countryiso3code"], "year": record["date"], "value": record["value"]}
        for record in records
        if record["countryiso3code"] and record["value"] is not None
    ]

    # Save the rows with the indicator's source and full name
    meta = {"source": url, "indicator": code, "indicator_name": records[0]["indicator"]["value"]}
    write_rows_json(WORLDBANK_DIR / f"{name}.json", meta, rows)
    print(f"    {len(rows)} economies with a value")


def main() -> None:
    """Fetch country indicators and metadata from the World Bank API and save them as raw JSON.

    Saves data for every economy the API returns; filtering to the pinned
    country list happens in processing, so aggregates like "World" are kept.
    """

    session = make_session()

    # Save the country metadata: region, income level, capital, coordinates
    fetch_country_metadata(session)

    # Save each indicator's most recent non-empty value per economy
    indicators = {code: (name, None) for code, name in INDICATORS.items()} | OTHER_SOURCE_INDICATORS

    # Fetch each indicator in turn, pausing between them
    for code, (name, source) in indicators.items():
        fetch_indicator(session, code, name, source)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
