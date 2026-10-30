"""World Bank features (wb_ columns), from data/raw_data/countries/worldbank/."""

import json

import pandas as pd

from common import RAW_DIR
from qbank.features import Source

WB_DIR = RAW_DIR / "worldbank"
PREFIX = "wb_"
METADATA_FILE = "countries"  # every other file is one indicator
METADATA_COLUMNS = ["region", "income_level", "lending_type", "capital", "latitude", "longitude"]


class WorldBankSource(Source):
    prefix = PREFIX
    key = "iso3"

    def load(self) -> tuple[pd.DataFrame, dict]:
        # Country metadata: region, income level, capital, coordinates.
        meta = json.loads((WB_DIR / f"{METADATA_FILE}.json").read_text())["rows"]
        df = pd.DataFrame(meta).set_index("iso3")[METADATA_COLUMNS]
        df[["latitude", "longitude"]] = df[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
        df = df.add_prefix(PREFIX)
        descriptions = {c: f"World Bank country metadata: {c.removeprefix(PREFIX).replace('_', ' ')}"
                        for c in df.columns}

        # Indicators: one file each, holding the most recent value per country.
        for path in sorted(WB_DIR.glob("*.json")):
            if path.stem == METADATA_FILE:
                continue
            data = json.loads(path.read_text())
            col = f"{PREFIX}{path.stem}"
            df[col] = pd.Series({r["iso3"]: float(r["value"]) for r in data["rows"]})
            descriptions[col] = f"World Bank: {data['indicator_name']} ({data['indicator']}), most recent year"

        df.index.name = "iso3"
        return df, descriptions
