"""Fetch country indicators and metadata from the World Bank API.

Saves the most recent non-empty value of each indicator (with its year) for
every economy the API returns, plus the country metadata (region, income
level, ...), under data/raw_data/countries/worldbank/. Filtering to the pinned
country list happens in processing, so aggregates like "World" are kept here.

Usage: uv run data/data_scripts/countries/fetch_worldbank.py
"""

import time

import requests

from common import RAW_DIR, make_session
from qbank.fetch import REQUEST_TIMEOUT, write_rows_json

OUT_DIR = RAW_DIR / "worldbank"
API = "https://api.worldbank.org/v2"
PER_PAGE = 500  # records per API page
PAUSE = 0.5  # seconds between indicator downloads

# indicator code -> short name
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

# Indicators from other World Bank databases: code -> (short name, source id).
# Worldwide Governance Indicators (source 3): Voice and Accountability, a
# democracy proxy, with its standard error (for soft answers).
WGI = 3
OTHER_SOURCE_INDICATORS = {
    "GOV_WGI_VA.EST": ("voice_accountability", WGI),
    "GOV_WGI_VA.SE": ("voice_accountability_se", WGI),
}


def get_all_pages(session: requests.Session, url: str, params: dict) -> list[dict]:
    """The API returns [paging_info, records]; walk every page."""
    records, page = [], 1
    while True:
        resp = session.get(url, params={**params, "format": "json", "per_page": PER_PAGE, "page": page},
                           timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        body = resp.json()
        if len(body) < 2:  # error responses are [{"message": [...]}]
            raise RuntimeError(f"{url}: {body}")
        info, batch = body
        records.extend(batch or [])
        if page >= info["pages"]:
            return records
        page += 1


def main() -> None:
    session = make_session()

    # Country metadata: region, income level, capital, coordinates.
    print("fetching country metadata ...")
    url = f"{API}/country"
    countries = get_all_pages(session, url, {})
    rows = [
        {
            "iso3": c["id"],
            "iso2": c["iso2Code"],
            "name": c["name"],
            "region": c["region"]["value"],
            "income_level": c["incomeLevel"]["value"],
            "lending_type": c["lendingType"]["value"],
            "capital": c["capitalCity"],
            "longitude": c["longitude"],
            "latitude": c["latitude"],
        }
        for c in countries
    ]
    write_rows_json(OUT_DIR / "countries.json", {"source": url}, rows)
    print(f"    {len(rows)} economies")

    # Indicators: the most recent non-empty value per economy.
    indicators = {code: (name, None) for code, name in INDICATORS.items()} | OTHER_SOURCE_INDICATORS
    for code, (name, source) in indicators.items():
        print(f"fetching {code} ({name}) ...")
        url = f"{API}/country/all/indicator/{code}"
        params = {"mrnev": 1}  # mrnev = most recent non-empty value
        if source is not None:
            params["source"] = source
        records = get_all_pages(session, url, params)
        rows = [
            {"iso3": r["countryiso3code"], "year": r["date"], "value": r["value"]}
            for r in records
            if r["countryiso3code"] and r["value"] is not None
        ]
        meta = {"source": url, "indicator": code, "indicator_name": records[0]["indicator"]["value"]}
        write_rows_json(OUT_DIR / f"{name}.json", meta, rows)
        print(f"    {len(rows)} economies with a value")
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
