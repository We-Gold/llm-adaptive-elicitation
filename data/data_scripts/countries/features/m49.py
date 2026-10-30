"""UN M49 features (m49_ columns), from data/raw_data/countries/un_m49/m49.csv."""

import csv

import pandas as pd

from common import RAW_DIR
from qbank.features import Source

# M49 table header -> column name.
COLUMNS = {
    "Region Name": "m49_region",
    "Sub-region Name": "m49_subregion",
    "Intermediate Region Name": "m49_intermediate_region",
    "M49 Code": "m49_code",
    "Least Developed Countries (LDC)": "m49_least_developed",
    "Land Locked Developing Countries (LLDC)": "m49_landlocked_developing",
    "Small Island Developing States (SIDS)": "m49_small_island_developing",
    "Developed / Developing Countries": "m49_developed_developing",
}


class M49Source(Source):
    prefix = "m49_"
    key = "iso3"

    def load(self) -> tuple[pd.DataFrame, dict]:
        with open(RAW_DIR / "un_m49" / "m49.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        df = pd.DataFrame(rows).set_index("ISO-alpha3 Code")[list(COLUMNS)].rename(columns=COLUMNS)
        df = df.replace("", None)
        df.index.name = "iso3"
        return df, {new: f"UN M49: {old}" for old, new in COLUMNS.items()}
