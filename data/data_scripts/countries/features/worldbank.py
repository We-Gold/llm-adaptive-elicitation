import json

import pandas as pd

from common import WORLDBANK_DIR, WORLDBANK_METADATA
from qbank.features import Source, SourceFeatures

PREFIX = "wb_"
METADATA_COLUMNS = ["region", "income_level", "lending_type", "capital", "latitude", "longitude"]


class WorldBankSource(Source):
    """World Bank metadata and indicator features (wb_ columns), from the raw World Bank files."""

    prefix = PREFIX
    key = "iso3"

    def load(self) -> SourceFeatures:
        """Read the raw World Bank files and return their metadata and indicator columns, keyed by iso3."""

        # Load the country metadata: region, income level, capital, coordinates
        metadata = json.loads((WORLDBANK_DIR / f"{WORLDBANK_METADATA}.json").read_text())["rows"]
        table = pd.DataFrame(metadata).set_index("iso3")[METADATA_COLUMNS]
        table[["latitude", "longitude"]] = table[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
        table = table.add_prefix(PREFIX)
        descriptions = {column: f"World Bank country metadata: {column.removeprefix(PREFIX).replace('_', ' ')}"
                        for column in table.columns}

        # Add one column per indicator file, each holding the most recent value per country
        for path in sorted(WORLDBANK_DIR.glob("*.json")):
            # Skip the metadata file, loaded above
            if path.stem == WORLDBANK_METADATA:
                continue

            indicator = json.loads(path.read_text())
            column = f"{PREFIX}{path.stem}"
            table[column] = pd.Series({row["iso3"]: float(row["value"]) for row in indicator["rows"]})
            descriptions[column] = (f"World Bank: {indicator['indicator_name']} ({indicator['indicator']}), "
                                    "most recent year")

        table.index.name = "iso3"

        return SourceFeatures(table, descriptions)
