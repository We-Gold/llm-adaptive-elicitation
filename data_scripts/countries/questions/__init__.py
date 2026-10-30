"""The countries dataset's questions, as qbank question families.

Each module defines a FAMILIES list; build_questions.py runs them in order:
  numeric      thresholds on numbers (population, area, GDP, latitude, ...)
  regions      UN / World Bank regions, continents, income and UN status
  geography    coast, driving side and shared land borders
  culture      official languages, currencies, government and legal system
  flags        flag colours and design elements
  memberships  international organisations
Shared pieces: columns (source names, column helpers) and parsing (Factbook text).
"""
