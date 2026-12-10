import csv

import pandas as pd

from common import M49_CSV, UN_M49_DIR
from qbank.features import Source, SourceFeatures

# Map each M49 table header to its column name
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
    """UN M49 region and development-status features (m49_ columns), from the raw M49 table."""

    prefix = "m49_"
    key = "iso3"

    def load(self) -> SourceFeatures:
        """Read the raw M49 table and return its region and development-status columns, keyed by iso3."""

        # Read the raw M49 table
        with open(UN_M49_DIR / M49_CSV, newline="") as file:
            rows = list(csv.DictReader(file))

        # Keep and rename the wanted columns, reading blanks as missing
        table = pd.DataFrame(rows).set_index("ISO-alpha3 Code")[list(COLUMNS)].rename(columns=COLUMNS)
        table = table.replace("", None)
        table.index.name = "iso3"

        return SourceFeatures(table, {new: f"UN M49: {old}" for old, new in COLUMNS.items()})
