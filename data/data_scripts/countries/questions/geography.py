import re

import pandas as pd

from qbank.bank import Question, QuestionBank
from qbank.families import QuestionFamily, Single, contains, known

from .columns import FACTBOOK, WIKIDATA, AnswerFn
from .parsing import KILOMETERS, fb_number

ISLAND_COUNTRY = "island country"  # Wikidata "instance of" label
LEFT = "left"  # Wikidata driving side label

# Ignore Factbook land-border entries that are not borders with the named country (Cuba's border with
# the US Naval Base at Guantanamo Bay)
NOT_COUNTRY_BORDERS = ["US Naval Base at Guantanamo Bay"]

# Reword names that need an article or a shorter form inside a sentence
SENTENCE_NAMES = {
    "CHN": "China", "USA": "the United States", "GBR": "the United Kingdom", "NLD": "the Netherlands",
    "CAF": "the Central African Republic", "COD": "the Democratic Republic of the Congo",
    "COG": "the Republic of the Congo", "CZE": "the Czech Republic", "DOM": "the Dominican Republic",
    "ARE": "the United Arab Emirates", "GMB": "the Gambia", "BHS": "the Bahamas", "PHL": "the Philippines",
}

# Match the Factbook's spellings of neighbour names that differ from our names
FB_ALIASES = {
    "USA": ["US"], "GBR": ["UK"], "ARE": ["UAE"], "MMR": ["Burma"], "CZE": ["Czech Republic", "Czechia"],
    "CIV": ["Cote d'Ivoire"], "MKD": ["Macedonia"], "COD": ["Democratic Republic of the Congo"],
    "COG": ["Republic of the Congo"], "PSE": ["West Bank", "Gaza Strip"], "VAT": ["Holy See"],
    "CAF": ["Central African Republic"], "DOM": ["Dominican Republic"], "CHN": ["China"],
}


def km_is_zero(column: str) -> AnswerFn:
    """Build an answer function checking whether a Factbook length in km is zero."""
    return lambda bank: known(fb_number(bank.table[column], KILOMETERS), lambda v: v == 0)


def land_borders(bank: QuestionBank) -> dict[str, set[str]]:
    """Find the land neighbours of each country, returned as iso3 -> set of iso3.

    Wikidata borders include maritime neighbours (USA-Japan) and the odd error
    (Serbia-Albania), while the Factbook lists land borders as free text. A
    pair counts if Wikidata has it (in either direction) and either country's
    Factbook land-border text names the other.
    """

    table = bank.table

    # Convert the Wikidata neighbours to iso3 codes
    name_to_iso = {name: iso for iso, name in table["name"].items()}
    wikidata = {iso: {name_to_iso[name] for name in names}
                for iso, names in bank.sets("wd_shares_border_with").dropna().items()}

    # Remove the entries that are not country borders from the Factbook land-border text
    fb_text = table["fb_land_boundaries__border_countries"].fillna("")

    # Blank out each non-country entry
    for entry in NOT_COUNTRY_BORDERS:
        fb_text = fb_text.str.replace(entry, "", regex=False)

    # List the names each country goes by in Factbook text
    names = {iso: [table.at[iso, "name"]] + FB_ALIASES.get(iso, []) for iso in table.index}

    def mentions(iso: str, other: str) -> bool:
        """Check whether iso's Factbook land-border text names `other` as a whole word."""
        return any(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", fb_text[iso]) for name in names[other])

    land = {iso: set() for iso in table.index}

    # Add each Wikidata pair that either country's Factbook text confirms
    for country, neighbours in wikidata.items():
        for neighbour in neighbours:
            if mentions(country, neighbour) or mentions(neighbour, country):
                land[country].add(neighbour)
                land[neighbour].add(country)

    return land


class LandBorders(QuestionFamily):
    """One question per country: "Does it share a land border with X?"."""

    def add_to(self, bank: QuestionBank) -> None:
        """Add one land-border question per country to the bank."""

        table = bank.table
        land = land_borders(bank)

        # Treat countries with no land-border data at all as unknown, not "no"
        land_border = fb_number(table["fb_land_boundaries__total"], KILOMETERS)
        no_data = land_border.isna() & table["fb_land_boundaries__border_countries"].isna()

        # Add one question per country, in name order
        for other in sorted(table.index, key=lambda iso: table.at[iso, "name"]):
            # Answer yes for its land neighbours, leaving countries without border data unknown
            answers = pd.Series({iso: other in land[iso] for iso in table.index}, dtype="boolean")
            answers[no_data & ~answers] = None

            # Add the question, naming the country as it reads in a sentence
            name = SENTENCE_NAMES.get(other, table.at[other, "name"])
            bank.add(Question(
                id=f"borders_{other.lower()}", text=f"Does it share a land border with {name}?", group="land_border",
                source=f"{WIKIDATA} + {FACTBOOK}",
                rule=f"{other} in wd_shares_border_with and named in fb_land_boundaries__border_countries",
                answers=answers))


# Collect the coast, driving side and shared land border questions
FAMILIES = [
    Single("landlocked", "Is it landlocked?", "coast", FACTBOOK, "coastline == 0 km", km_is_zero("fb_coastline")),
    Single("no_land_borders", "Does it have no land borders at all?", "coast", FACTBOOK,
           "land boundaries == 0 km", km_is_zero("fb_land_boundaries__total")),
    Single("island_country", "Is it an island country?", "coast", WIKIDATA, f"{ISLAND_COUNTRY!r} in wd_instance_of",
           lambda bank: contains(bank.sets("wd_instance_of"), ISLAND_COUNTRY)),
    Single("drives_left", "Do people there drive on the left?", "driving", WIKIDATA, f"wd_driving_side == {LEFT!r}",
           lambda bank: known(bank.table["wd_driving_side"], lambda side: side == LEFT)),
    LandBorders(),
]
