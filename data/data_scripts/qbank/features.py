import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import NamedTuple

import pandas as pd

FEATURES_CSV = "features.csv"
COLUMNS_CSV = "columns.csv"
BASE_SOURCE = "base"


class SourceFeatures(NamedTuple):
    """One source's feature columns (indexed by the source's key) and a description of each column."""

    table: pd.DataFrame
    descriptions: dict[str, str]


class BuiltFeatures(NamedTuple):
    """A built feature table and its data dictionary (column, source, description, non_null)."""

    table: pd.DataFrame
    columns: pd.DataFrame


class Source(ABC):
    """One raw data source, turned into prefixed feature columns.

    Subclasses set `prefix` (e.g. "wd_") and `key`, the base-table column
    their rows are indexed by (e.g. "qid"), and implement load().
    """

    prefix: str
    key: str

    @abstractmethod
    def load(self) -> SourceFeatures:
        """Read the source's raw files and return its features indexed by `key`, with column descriptions."""


class FeatureTable:
    """A dataset's feature table: one row per entity, joined from several sources.

    The sources are joined onto a base table of entities, then hand corrections
    from an overrides CSV are applied.
    """

    def __init__(self, base: pd.DataFrame, base_descriptions: dict[str, str], sources: list[Source],
                 key: str, overrides_csv: Path | None = None, sort_by: str | None = None):
        """Set up the join of the sources onto a base table of entities, with optional corrections and row order."""

        self.base = base
        self.base_descriptions = base_descriptions
        self.sources = sources
        self.key = key
        self.overrides_csv = overrides_csv
        self.sort_by = sort_by

    def build(self) -> BuiltFeatures:
        """Join, correct and sort the features, and return the table with its data dictionary."""

        # Join each source on its key column
        table = self.base[list(self.base_descriptions)]
        descriptions = dict(self.base_descriptions)

        # Add each source's columns and descriptions
        for source in self.sources:
            features, source_descriptions = source.load()
            table = table.join(features, on=source.key)
            descriptions |= source_descriptions

        # Fix known source errors, then order the rows
        if self.overrides_csv:
            table = apply_overrides(table, self.overrides_csv, self.key)

        # Order the rows when a sort column is given
        if self.sort_by:
            table = table.sort_values(self.sort_by).reset_index(drop=True)

        return BuiltFeatures(table, self.data_dictionary(table, descriptions))

    def data_dictionary(self, table: pd.DataFrame, descriptions: dict[str, str]) -> pd.DataFrame:
        """Describe each column of the table: its source (from its prefix), description and non-missing count."""

        source_names = {source.prefix: source.prefix.rstrip("_") for source in self.sources}
        coverage = table.notna().sum()

        def source_of(column: str) -> str:
            """Name the source whose prefix the column starts with, or the base table if none does."""
            return next((name for prefix, name in source_names.items() if column.startswith(prefix)), BASE_SOURCE)

        return pd.DataFrame({
            "column": table.columns,
            "source": [source_of(column) for column in table.columns],
            "description": [descriptions.get(column, "") for column in table.columns],
            "non_null": [int(coverage[column]) for column in table.columns],
        })

    def write(self, out_dir: Path, features_csv: str = FEATURES_CSV) -> pd.DataFrame:
        """Build the features, write the table and data dictionary to out_dir, and return the dictionary."""

        table, columns = self.build()
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / features_csv, index=False)
        columns.to_csv(out_dir / COLUMNS_CSV, index=False)

        return columns


def apply_overrides(table: pd.DataFrame, overrides_csv: Path, key: str) -> pd.DataFrame:
    """Replace the values listed in an overrides CSV (<key>, column, value, reason), printing each change.

    Return the corrected table, and fail loudly on an unknown entity or column.
    """

    with open(overrides_csv, newline="") as file:
        overrides = list(csv.DictReader(file))

    # Set each listed cell, failing loudly on an unknown entity or column
    table = table.set_index(key)

    # Apply each override, logging the value it replaces
    for override in overrides:
        entity, column, value = override[key], override["column"], override["value"]

        # Reject an override for an unknown entity or column
        if entity not in table.index or column not in table.columns:
            raise KeyError(f"override for unknown {key}/column: {entity} {column}")

        before = table.at[entity, column]
        table.at[entity, column] = value
        print(f"override {entity}.{column}: {before!r} -> {value!r}")

    return table.reset_index()
