# Countries Dataset

`data_scripts/countries/countries.csv` pins the country universe: 193 UN members + 2 observers
(Vatican City, Palestine), keyed by ISO3, Wikidata QID, and FIPS (the CIA Factbook's file codes).

Fetch scripts write untouched source data to `raw_data/countries/<source>/`:

| Script | Source | Output |
|---|---|---|
| `fetch_wikidata.py` (`--only P30 ...`) | Wikidata SPARQL | continent, borders, languages, currency, memberships, flag colours, ... (full statements with qualifiers) |
| `fetch_worldbank.py` | World Bank API | latest GDP, GDP per capita, population, area, life expectancy, urbanisation, ... + income level |
| `fetch_factbook.py` | [factbook/factbook.json](https://github.com/factbook/factbook.json) (pinned commit) | location/bordering seas, coastline, climate, government type, independence, religions |
| `fetch_un_m49.py` | UN M49 | region / sub-region, LDC / landlocked-developing / small-island-developing flags |

Run with `uv run data_scripts/countries/<script>`.

`build_features.py` merges all sources into `processed_data/countries/countries.csv`: one row per
country, original (not yes/no) features, columns prefixed by source (`wd_`, `wb_`, `fb_`, `m49_`).
`processed_data/countries/columns.csv` describes each column and its coverage.

Known source errors are corrected by hand in `data_scripts/countries/overrides.csv` (iso3, column,
value, reason), applied at the end of the build.