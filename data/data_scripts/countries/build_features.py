"""Merge the raw country sources into one wide feature table.

Reads everything under data/raw_data/countries/ and writes, to
data/processed_data/countries/:
  countries.csv  one row per pinned country, one column per raw feature
  columns.csv    a data dictionary: source, description and coverage per column

Features keep their original form (labels, numbers, Factbook text); they are
not turned into yes/no questions. Columns are prefixed by source:
  wd_   Wikidata          (multi-valued features joined with "; ")
  wb_   World Bank        (most recent available year)
  fb_   CIA World Factbook (cleaned text; year-series fields keep the latest year)
  m49_  UN M49 regions
The sources live in the features/ package; known source errors are fixed
from data/curated_data/countries/overrides.csv.

Usage: uv run data/data_scripts/countries/build_features.py
"""

import pandas as pd

from common import CURATED_DIR, PROCESSED_DIR, load_countries
from features.factbook import FactbookSource
from features.m49 import M49Source
from features.wikidata import WikidataSource
from features.worldbank import WorldBankSource
from qbank.features import FeatureTable

FEATURES_CSV = "countries.csv"
BASE_COLUMNS = {
    "iso3": "ISO 3166-1 alpha-3 code",
    "qid": "Wikidata item id",
    "fips": "FIPS 10-4 / GEC code (CIA Factbook file name)",
    "name": "Common English name",
    "un_status": "UN member or observer state",
}


def main() -> None:
    features = FeatureTable(
        base=pd.DataFrame(load_countries()),
        base_descriptions=BASE_COLUMNS,
        sources=[WikidataSource(), WorldBankSource(), FactbookSource(), M49Source()],
        key="iso3",
        overrides_csv=CURATED_DIR / "overrides.csv",
        sort_by="name",
    )
    columns = features.write(PROCESSED_DIR, FEATURES_CSV)

    print(f"{len(columns)} columns -> {PROCESSED_DIR / FEATURES_CSV}")
    print(columns.groupby("source")["column"].count().to_string())


if __name__ == "__main__":
    main()
