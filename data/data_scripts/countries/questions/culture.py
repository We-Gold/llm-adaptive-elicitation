"""Official language, currency, plug, government, legal system, voting and citizenship questions."""

import re

from qbank.families import Keyword, SetMembership, Single, known

from .columns import FACTBOOK, WIKIDATA
from .parsing import LEADING_AGE, fb_number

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
PRESIDENTIAL = r"(?<!semi-)presidential republic"
PARLIAMENTARY = r"parliamentary"
SEMI_PRESIDENTIAL = r"semi-presidential"
ABSOLUTE_MONARCHY = r"absolute monarchy"
COMMUNIST = r"communist"
COMPULSORY = r"compulsory"
STANDARD_VOTING_AGE = 18

# Wikidata plug and socket labels -> IEC letter type.
PLUG_TYPES = {
    "NEMA 1-15": "A", "NEMA 5-15": "B", "Europlug": "C", "BS 546": "D", "Type E": "E", "Schuko": "F",
    "BS 1363": "G", "AC power plugs and sockets: British and related types": "G", "Type H": "H",
    "AS/NZS 3112": "I", "SN 441011": "J", "Type K": "K", "Type L": "L", "IEC 60906-1": "N",
}
PLUG_NAMES = {
    "A": "Type A (US two flat pins)", "B": "Type B (US three-pin)", "C": "Type C (Europlug)",
    "D": "Type D (old British round-pin)", "E": "Type E (French)", "F": "Type F (German Schuko)",
    "G": "Type G (British three-pin)", "H": "Type H (Israeli)", "I": "Type I (Australian)",
    "J": "Type J (Swiss)", "K": "Type K (Danish)", "L": "Type L (Italian)", "N": "Type N (Brazilian)",
}


def starts_yes_no(column):
    """Factbook "yes ..." / "no ..." fields; anything else is unknown."""
    def answer(text):
        m = re.match(r"(yes|no)\b", text.strip(), re.I)
        return None if m is None else m.group(1).lower() == "yes"
    return lambda bank: known(bank.table[column], answer).astype("boolean")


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
    Keyword("presidential_republic", "Is it a presidential republic?", "government", FACTBOOK,
            "fb_government_type", PRESIDENTIAL),
    Keyword("parliamentary", "Does it have a parliamentary system?", "government", FACTBOOK,
            "fb_government_type", PARLIAMENTARY),
    Keyword("semi_presidential", "Is it a semi-presidential republic (like France)?", "government", FACTBOOK,
            "fb_government_type", SEMI_PRESIDENTIAL),
    Keyword("absolute_monarchy", "Is it an absolute monarchy?", "government", FACTBOOK,
            "fb_government_type", ABSOLUTE_MONARCHY),
    Keyword("communist", "Is it a communist state?", "government", FACTBOOK, "fb_government_type", COMMUNIST),
    Keyword("legal_common_law", "Is its legal system based (at least partly) on English common law?", "legal",
            FACTBOOK, "fb_legal_system", COMMON_LAW),
    Keyword("legal_islamic_law", "Does its legal system draw on Islamic (sharia) law?", "legal", FACTBOOK,
            "fb_legal_system", ISLAMIC_LAW),
    SetMembership("plug_type", "wd_electrical_plug_type", WIKIDATA, "Does it use {v} plugs?",
                  label=PLUG_NAMES.get, normalize=PLUG_TYPES.get, rule_note="labels mapped to IEC letter types"),
    Keyword("compulsory_voting", "Is voting compulsory there?", "voting", FACTBOOK, "fb_suffrage", COMPULSORY),
    Single("voting_age_over_18", "Is the voting age above 18?", "voting", FACTBOOK,
           f"voting age > {STANDARD_VOTING_AGE}",
           lambda bank: known(fb_number(bank.table["fb_suffrage"], LEADING_AGE), lambda v: v > STANDARD_VOTING_AGE)),
    Single("voting_age_under_18", "Can people vote before they turn 18?", "voting", FACTBOOK,
           f"voting age < {STANDARD_VOTING_AGE}",
           lambda bank: known(fb_number(bank.table["fb_suffrage"], LEADING_AGE), lambda v: v < STANDARD_VOTING_AGE)),
    Single("citizenship_by_birth", "Does anyone born there automatically become a citizen?", "citizenship",
           FACTBOOK, "fb_citizenship__citizenship_by_birth starts with yes",
           starts_yes_no("fb_citizenship__citizenship_by_birth")),
    Single("dual_citizenship", "Does it allow dual citizenship?", "citizenship", FACTBOOK,
           "fb_citizenship__dual_citizenship_recognized starts with yes (no -> no, other -> unknown)",
           starts_yes_no("fb_citizenship__dual_citizenship_recognized")),
]
