# Countries Dataset

Folder layout:

| Folder | Contents |
|---|---|
| `data/raw_data/countries/` | untouched downloads from each source |
| `data/curated_data/countries/` | hand- or agent-made inputs: the country list, corrections, agent-scored answers |
| `data/processed_data/countries/` | outputs, fully rebuilt by the build scripts |
| `data/data_scripts/countries/` | code only |

The code is split into a generic package and the countries configuration:

- `data/data_scripts/qbank/` (installed with the project, so `import qbank` works anywhere) has no
  country-specific code:
  - `paths.DatasetPaths("<name>")`: the raw / curated / processed folders of a dataset
  - `fetch`: polite HTTP session with retries, raw-file writing
  - `features`: `Source` (one raw source → prefixed columns; subclass and implement `load()`) and
    `FeatureTable` (joins sources onto a base table, applies an overrides CSV, writes the data dictionary)
  - `families`: generic question families: `Thresholds` (round-number cut-offs), `Categories`,
    `SetMembership`, `Keyword`, `Single`, `AgentScored`; subclass `QuestionFamily` for anything special
  - `bank.QuestionBank`: runs families, merges disagreeing sources, applies per-answer
    overrides, drops near-constant / duplicate questions, writes `questions.csv` / `answers.csv`
- `data/data_scripts/countries/features/`: one `Source` subclass per source
- `data/data_scripts/countries/questions/`: mostly `FAMILIES` lists configuring the generic families;
  custom logic is in `geography.LandBorders` and `memberships.Membership`

A new dataset (say `animals`) needs a fetch script per source, a `Source` per source, and lists of
question families; the build scripts are each a few lines.

`data/curated_data/countries/country_list.csv` pins the country universe: 193 UN members + 2 observers
(Vatican City, Palestine), keyed by ISO3, Wikidata QID, and FIPS (the CIA Factbook's file codes).

Fetch scripts write untouched source data to `data/raw_data/countries/<source>/`:

| Script | Source | Output |
|---|---|---|
| `fetch_wikidata.py` (`--only P30 ...`) | Wikidata SPARQL | continent, borders, languages, currency, memberships, flag colours, ... (full statements with qualifiers) |
| `fetch_worldbank.py` | World Bank API | latest GDP, GDP per capita, population, area, life expectancy, urbanisation, ... + income level |
| `fetch_factbook.py` | [factbook/factbook.json](https://github.com/factbook/factbook.json) (pinned commit) | location/bordering seas, coastline, climate, government type, independence, religions |
| `fetch_un_m49.py` | UN M49 | region / sub-region, LDC / landlocked-developing / small-island-developing flags |

Run with `uv run data/data_scripts/countries/<script>`.

`build_features.py` merges all sources into `data/processed_data/countries/countries.csv`: one row per
country, original (not yes/no) features, columns prefixed by source (`wd_`, `wb_`, `fb_`, `m49_`).
`data/processed_data/countries/columns.csv` describes each column and its coverage.

Known source errors are corrected by hand in `data/curated_data/countries/overrides.csv` (iso3, column,
value, reason), applied at the end of the build. The per-source code lives in
`data/data_scripts/countries/features/`.
## Questions

`build_questions.py` turns the feature table into yes/no questions. The generators live in
`data/data_scripts/countries/questions/`, one module per family (numeric thresholds, regions, geography,
culture, economy, flags, memberships, external inputs). Outputs:

- `data/processed_data/countries/questions.csv`: wording, group, source, the exact rule, and yes / no /
  unknown counts per question.
- `data/processed_data/countries/answers.csv`: one row per country, one column per question id;
  `1` yes, `0` no, blank unknown.
- `data/processed_data/countries/question_conflicts.csv`: membership cells where Wikidata and the
  Factbook disagree, with the researched answer.

Numeric features get thresholds at round numbers near the median and the top / bottom 25%, 10%
and 5%, so the bank mixes broad splits with narrow questions. Category and set features (regions,
official languages, currencies, plug types, memberships, flag colours, land borders, trade partners)
get one question per value. Long Factbook lists (top exports, natural resources, farm products) only
get questions for a hand-picked set of recognisable items, listed in `questions/economy.py`. Questions with fewer than 2 yes (or no) answers, and questions that duplicate or mirror an
earlier one, are dropped.

Two hand-reviewed inputs in `data/curated_data/countries/` extend the scripted rules:

- `agent_questions.csv` + `agent_answers.csv`: questions over Factbook text (climate, terrain,
  religion, natural hazards, coasts, independence, national symbols) that are hard to score with a
  regex. An LLM agent answered them from the given text only, quoting evidence for each answer.
  The `check_` questions repeat scripted ones to measure agreement (landlocked 194/194,
  monarchy 193/194).
- `answer_overrides.csv`: per-cell corrections researched with web search (with reason and source
  URL), for the source conflicts and a few known errors; applied last.
