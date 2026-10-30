"""Feature tables: one row per entity, joined from several sources."""

import csv
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

FEATURES_CSV = "features.csv"
COLUMNS_CSV = "columns.csv"
BASE_SOURCE = "base"


class Source(ABC):
    """One raw data source, turned into prefixed feature columns.

    Subclasses set `prefix` (e.g. "wd_") and `key`, the base-table column
    their rows are indexed by (e.g. "qid"), and implement load().
    """

    prefix: str
    key: str

    @abstractmethod
    def load(self) -> tuple[pd.DataFrame, dict[str, str]]:
        """Features indexed by `key`, plus a description of each column."""


class FeatureTable:
    """Join sources onto a base table of entities and apply hand corrections."""

    def __init__(self, base: pd.DataFrame, base_descriptions: dict[str, str], sources: list[Source],
                 key: str, overrides_csv: Path | None = None, sort_by: str | None = None):
        self.base = base
        self.base_descriptions = base_descriptions
        self.sources = sources
        self.key = key
        self.overrides_csv = overrides_csv
        self.sort_by = sort_by

    def build(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The feature table and its data dictionary (column, source, description, non_null)."""
        # Join each source on its key column.
        table = self.base[list(self.base_descriptions)]
        descriptions = dict(self.base_descriptions)
        for source in self.sources:
            features, desc = source.load()
            table = table.join(features, on=source.key)
            descriptions |= desc

        # Fix known source errors, then order the rows.
        if self.overrides_csv:
            table = apply_overrides(table, self.overrides_csv, self.key)
        if self.sort_by:
            table = table.sort_values(self.sort_by).reset_index(drop=True)

        # Data dictionary with each column's source and coverage.
        prefixes = {s.prefix: s.prefix.rstrip("_") for s in self.sources}
        coverage = table.notna().sum()
        columns = pd.DataFrame({
            "column": table.columns,
            "source": [next((name for p, name in prefixes.items() if c.startswith(p)), BASE_SOURCE)
                       for c in table.columns],
            "description": [descriptions.get(c, "") for c in table.columns],
            "non_null": [int(coverage[c]) for c in table.columns],
        })
        return table, columns

    def write(self, out_dir: Path, features_csv: str = FEATURES_CSV) -> pd.DataFrame:
        """Build and write the table and data dictionary; returns the dictionary."""
        table, columns = self.build()
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / features_csv, index=False)
        columns.to_csv(out_dir / COLUMNS_CSV, index=False)
        return columns


def apply_overrides(table: pd.DataFrame, overrides_csv: Path, key: str) -> pd.DataFrame:
    """Replace values listed in an overrides CSV (<key>, column, value, reason), printing each change."""
    with open(overrides_csv, newline="") as f:
        overrides = list(csv.DictReader(f))

    table = table.set_index(key)
    for o in overrides:
        if o[key] not in table.index or o["column"] not in table.columns:
            raise KeyError(f"override for unknown {key}/column: {o[key]} {o['column']}")
        before = table.at[o[key], o["column"]]
        table.at[o[key], o["column"]] = o["value"]
        print(f"override {o[key]}.{o['column']}: {before!r} -> {o['value']!r}")
    return table.reset_index()
