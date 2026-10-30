"""Coast, driving side and shared land border questions."""

import re

import pandas as pd

from qbank.bank import QuestionBank
from qbank.families import QuestionFamily, Single, contains, known

from .columns import FACTBOOK, WIKIDATA
from .parsing import KILOMETERS, fb_number

ISLAND_COUNTRY = "island country"  # Wikidata "instance of" label
LEFT = "left"  # Wikidata driving side label

# Factbook land-border entries that are not borders with the named country:
# Cuba's border with the US Naval Base at Guantanamo Bay.
NOT_COUNTRY_BORDERS = ["US Naval Base at Guantanamo Bay"]

# Names that need an article or a shorter form inside a sentence.
SENTENCE_NAMES = {
    "CHN": "China", "USA": "the United States", "GBR": "the United Kingdom", "NLD": "the Netherlands",
    "CAF": "the Central African Republic", "COD": "the Democratic Republic of the Congo",
    "COG": "the Republic of the Congo", "CZE": "the Czech Republic", "DOM": "the Dominican Republic",
    "ARE": "the United Arab Emirates", "GMB": "the Gambia", "BHS": "the Bahamas", "PHL": "the Philippines",
}

# Factbook spellings of neighbour names that differ from our names.
FB_ALIASES = {
    "USA": ["US"], "GBR": ["UK"], "ARE": ["UAE"], "MMR": ["Burma"], "CZE": ["Czech Republic", "Czechia"],
    "CIV": ["Cote d'Ivoire"], "MKD": ["Macedonia"], "COD": ["Democratic Republic of the Congo"],
    "COG": ["Republic of the Congo"], "PSE": ["West Bank", "Gaza Strip"], "VAT": ["Holy See"],
    "CAF": ["Central African Republic"], "DOM": ["Dominican Republic"], "CHN": ["China"],
}


def km_is_zero(column):
    return lambda bank: known(fb_number(bank.table[column], KILOMETERS), lambda v: v == 0)


def land_borders(bank: QuestionBank) -> dict[str, set[str]]:
    """Land neighbours of each country (iso3 -> set of iso3).

    Wikidata borders include maritime neighbours (USA-Japan) and the odd error
    (Serbia-Albania), while the Factbook lists land borders as free text. A
    pair counts if Wikidata has it (in either direction) and either country's
    Factbook land-border text names the other.
    """
    t = bank.table

    # Wikidata neighbours, as iso3 codes.
    name_to_iso = {name: iso for iso, name in t["name"].items()}
    wikidata = {iso: {name_to_iso[n] for n in names}
                for iso, names in bank.sets("wd_shares_border_with").dropna().items()}

    # Factbook land-border text, without entries that are not country borders.
    fb_text = t["fb_land_boundaries__border_countries"].fillna("")
    for entry in NOT_COUNTRY_BORDERS:
        fb_text = fb_text.str.replace(entry, "", regex=False)
    names = {iso: [t.at[iso, "name"]] + FB_ALIASES.get(iso, []) for iso in t.index}

    def mentions(iso, other):
        """Whether iso's Factbook land-border text names `other` as a whole word."""
        return any(re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", fb_text[iso]) for n in names[other])

    # Keep the Wikidata pairs that the Factbook confirms, in both directions.
    land = {iso: set() for iso in t.index}
    for a, neighbours in wikidata.items():
        for b in neighbours:
            if mentions(a, b) or mentions(b, a):
                land[a].add(b)
                land[b].add(a)
    return land


class LandBorders(QuestionFamily):
    """One question per country: "Does it share a land border with X?"."""

    def add_to(self, bank: QuestionBank) -> None:
        t = bank.table
        land = land_borders(bank)

        # Countries with no land-border data at all are unknown, not "no".
        land_border = fb_number(t["fb_land_boundaries__total"], KILOMETERS)
        no_data = land_border.isna() & t["fb_land_boundaries__border_countries"].isna()

        for other in sorted(t.index, key=lambda iso: t.at[iso, "name"]):
            answers = pd.Series({iso: other in land[iso] for iso in t.index}, dtype="boolean")
            answers[no_data & ~answers] = None
            name = SENTENCE_NAMES.get(other, t.at[other, "name"])
            bank.add(f"borders_{other.lower()}", f"Does it share a land border with {name}?", "land_border",
                     f"{WIKIDATA} + {FACTBOOK}",
                     f"{other} in wd_shares_border_with and named in fb_land_boundaries__border_countries", answers)


FAMILIES = [
    Single("landlocked", "Is it landlocked?", "coast", FACTBOOK, "coastline == 0 km", km_is_zero("fb_coastline")),
    Single("no_land_borders", "Does it have no land borders at all?", "coast", FACTBOOK,
           "land boundaries == 0 km", km_is_zero("fb_land_boundaries__total")),
    Single("island_country", "Is it an island country?", "coast", WIKIDATA, f"{ISLAND_COUNTRY!r} in wd_instance_of",
           lambda bank: contains(bank.sets("wd_instance_of"), ISLAND_COUNTRY)),
    Single("drives_left", "Do people there drive on the left?", "driving", WIKIDATA, f"wd_driving_side == {LEFT!r}",
           lambda bank: known(bank.table["wd_driving_side"], lambda v: v == LEFT)),
    LandBorders(),
]
