# Dataset

The dataset is a matrix of yes/no answers: one row per country (193 UN members, Vatican City and Palestine), one
column per question.

```python
from experiments.bank import CountryBank

bank = CountryBank.load()
bank.answers                     # [195, ~650]: 1 yes, 0 no, NaN unknown
```

## Rebuild it

```bash
make fetch-countries             # download every source again (slow)
make build-countries             # rebuild data/processed_data/countries/
```

| Folder | Contents |
|---|---|
| `data/raw_data/countries/` | untouched downloads: Wikidata, World Bank, CIA Factbook, UN M49 |
| `data/curated_data/countries/` | the country list, corrections, LLM-answered questions |
| `data/processed_data/countries/` | the build's outputs |
| `data/data_scripts/countries/` | the fetch and build scripts for countries |
| `data/data_scripts/qbank/` | the generic code, with nothing specific to countries |

## Features

`build_features.py` joins the sources into `countries.csv`, one row per country, with columns prefixed by source
(`wd_`, `wb_`, `fb_`, `m49_`). `columns.csv` describes each column. Known source errors are corrected in
`curated_data/countries/overrides.csv`.

## Questions

`build_questions.py` turns the features into questions:

| Output | Contents |
|---|---|
| `questions.csv` | wording, group, source, the rule that answers it, and answer counts |
| `answers.csv` | one row per country, one column per question id |
| `question_conflicts.csv` | cells where Wikidata and the Factbook disagree, with the researched answer |

- Numeric features get thresholds at round numbers near the median and the top and bottom 25%, 10% and 5%.
- Categories and sets (regions, languages, memberships, flag colours, borders) get one question per value.
- `agent_questions.csv` and `agent_answers.csv` hold questions over Factbook text that an LLM answered from the
  text, quoting its evidence.
- `answer_overrides.csv` holds per-cell corrections, with a reason and source URL, applied last.
- Questions with fewer than 2 yes or 2 no answers, and duplicates, are dropped.

## A new dataset

A new dataset needs a fetch script and a `qbank.features.Source` for each source, and lists of
`qbank.families.QuestionFamily`. The countries' lists are in `data/data_scripts/countries/questions/`.
