# dl-final-project

Python environment is managed with [uv](https://docs.astral.sh/uv/).

Run `uv sync` to set up the venv.

## Layout

- `data/raw_data/`: untouched downloads from each source
- `data/curated_data/`: hand- or agent-made inputs (entity lists, corrections, agent-scored answers)
- `data/processed_data/`: outputs, fully rebuilt by the build scripts
- `data/data_scripts/`: fetch and build scripts, plus the shared `qbank` package
- `docs/`: dataset documentation
- `notebooks/`: marimo notebooks

## Countries Dataset

See [here](./docs/countries-dataset.md) for more information.

## Notebooks

[marimo](https://marimo.io) notebooks live in `notebooks/`. Open one with
`uv run marimo edit notebooks/<name>.py` (or `marimo run` for a read-only app).

- `countries_eig_demo.py`: pick questions and answers, see which countries are still possible and
  which follow-up questions have the highest expected information gain.
