"""Official language, currency, government and legal system questions."""

from qbank.families import Keyword, SetMembership

from .columns import FACTBOOK, WIKIDATA

# Wikidata currency labels that read badly in "Does it use ...?".
CURRENCY_LABELS = {
    "euro": "the euro", "United States dollar": "the US dollar", "rand": "the South African rand",
    "new shekel": "the Israeli new shekel", "yen": "the Japanese yen", "renminbi": "the Chinese yuan (renminbi)",
    "pound sterling": "the British pound",
}

# English dialects folded into the language ("British English" -> "English").
ENGLISH = "English"
SIGN_LANGUAGE = "Sign Language"  # sign languages are skipped

# Keyword tests on the Factbook's government type and legal system.
MONARCHY = r"monarch"
FEDERAL = r"federa(l|tion)"
COMMON_LAW = r"common law"
ISLAMIC_LAW = r"islamic|sharia"


def normalize_language(lang: str) -> str | None:
    if SIGN_LANGUAGE in lang:
        return None
    return ENGLISH if lang.endswith(f" {ENGLISH}") else lang


FAMILIES = [
    SetMembership("official_language", "wd_official_language", WIKIDATA, "Is {v} an official language?",
                  normalize=normalize_language),
    SetMembership("currency", "wd_currency", WIKIDATA, "Does it use {v}?",
                  label=lambda cur: CURRENCY_LABELS.get(cur, f"the {cur}")),
    Keyword("monarchy", "Is it a monarchy?", "government", FACTBOOK, "fb_government_type", MONARCHY),
    Keyword("federal", "Does it have a federal system of government?", "government", FACTBOOK,
            "fb_government_type", FEDERAL),
    Keyword("legal_common_law", "Is its legal system based (at least partly) on English common law?", "legal",
            FACTBOOK, "fb_legal_system", COMMON_LAW),
    Keyword("legal_islamic_law", "Does its legal system draw on Islamic (sharia) law?", "legal", FACTBOOK,
            "fb_legal_system", ISLAMIC_LAW),
]
