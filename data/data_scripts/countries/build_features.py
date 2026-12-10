import pandas as pd

from common import CURATED_DIR, FEATURES_CSV, PROCESSED_DIR, load_countries
from features.factbook import FactbookSource
from features.m49 import M49Source
from features.wikidata import WikidataSource
from features.worldbank import WorldBankSource
from qbank.features import FeatureTable

BASE_COLUMNS = {
    "iso3": "ISO 3166-1 alpha-3 code",
    "qid": "Wikidata item id",
    "fips": "FIPS 10-4 / GEC code (CIA Factbook file name)",
    "name": "Common English name",
    "un_status": "UN member or observer state",
}


def main() -> None:
    """Merge the raw country sources into one wide feature table and write it with its data dictionary.

    Writes countries.csv (one row per pinned country, one column per raw
    feature) and columns.csv (source, description and coverage per column).
    Features keep their original form (labels, numbers, Factbook text), with
    columns prefixed by source: wd_ Wikidata, wb_ World Bank, fb_ CIA World
    Factbook, m49_ UN M49. Known source errors are fixed from overrides.csv.
    """

    # Join every source onto the pinned country list and write the table
    features = FeatureTable(
        base=pd.DataFrame(load_countries()),
        base_descriptions=BASE_COLUMNS,
        sources=[WikidataSource(), WorldBankSource(), FactbookSource(), M49Source()],
        key="iso3",
        overrides_csv=CURATED_DIR / "overrides.csv",
        sort_by="name",
    )
    columns = features.write(PROCESSED_DIR, FEATURES_CSV)

    # Print how many columns each source contributed
    print(f"{len(columns)} columns -> {PROCESSED_DIR / FEATURES_CSV}")
    print(columns.groupby("source")["column"].count().to_string())


if __name__ == "__main__":
    main()
