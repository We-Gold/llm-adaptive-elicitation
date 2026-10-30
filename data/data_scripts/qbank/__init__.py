"""Dataset-agnostic building blocks for "20 questions" datasets.

A dataset (countries, animals, ...) is built in two steps:

1. Features: a FeatureTable joins several Sources (one per raw data source)
   onto a base table of entities and applies hand corrections.
2. Questions: a QuestionBank runs a list of QuestionFamilies over the feature
   table, applies per-answer corrections, drops useless questions and writes
   the question list and answer matrix.

Modules:
  paths     DatasetPaths: raw / curated / processed folders of one dataset
  fetch     HTTP session, timestamps and raw-file writing for fetch scripts
  features  Source and FeatureTable
  bank      Question and QuestionBank
  families  generic question families (thresholds, categories, sets, ...)
  grids     round-number thresholds and number formatting
"""
