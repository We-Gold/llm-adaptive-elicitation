"""The countries dataset's questions, as qbank question families.

Each module defines a FAMILIES list; build_questions.py runs them in order:
  numeric      thresholds on numbers (population, area, GDP, latitude, energy mix, ...)
  regions      UN / World Bank regions, continents, income and UN status
  geography    coast, driving side and shared land borders
  culture      official languages, currencies, plugs, government, legal system, voting, citizenship
  economy      top exports, natural resources, farm products, trade partners
  flags        flag colours and design elements
  memberships  international organisations
Shared pieces: columns (source names, column helpers) and parsing (Factbook text).
"""
