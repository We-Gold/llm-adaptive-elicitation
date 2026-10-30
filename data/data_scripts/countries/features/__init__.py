"""The countries dataset's feature sources (qbank.features.Source subclasses).

Each module turns one source under data/raw_data/countries/ into prefixed columns:
  wikidata   WikidataSource   wd_ columns, keyed by Wikidata QID
  worldbank  WorldBankSource  wb_ columns, keyed by ISO3
  factbook   FactbookSource   fb_ columns, keyed by ISO3
  m49        M49Source        m49_ columns, keyed by ISO3
"""
