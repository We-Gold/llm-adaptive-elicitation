"""Region, continent, income and UN status questions."""

from qbank.families import Categories, SetMembership, Single, known

from .columns import UN_M49, WIKIDATA, WORLD_BANK

# World Bank income groups, lowest first.
INCOME_LEVELS = ["Low income", "Lower middle income", "Upper middle income", "High income"]
LOW, UPPER_MIDDLE, HIGH = (INCOME_LEVELS.index(level) for level in ("Low income", "Upper middle income", "High income"))

# Wikidata continent labels -> the continent named in the question.
CONTINENTS = {
    "Africa": "Africa", "Asia": "Asia", "Europe": "Europe", "North America": "North America",
    "Central America": "North America", "South America": "South America", "Oceania": "Oceania",
    "Insular Oceania": "Oceania", "Australian continent": "Oceania",
}

# Region names that need "the" inside a sentence.
REGION_LABELS = {"Americas": "the Americas", "Caribbean": "the Caribbean"}

M49_FLAG = "x"  # how M49 marks LDC / SIDS membership; blank means no
DEVELOPED = "Developed"
OBSERVER = "observer"


def income_is(test):
    """Answers from the World Bank income group's rank (0 = low ... 3 = high)."""
    return lambda bank: known(known(bank.table["wb_income_level"], INCOME_LEVELS.index), test)


def m49_flag(column):
    return lambda bank: bank.table[column].eq(M49_FLAG)


UN_REGIONS = [
    Categories("un_region", "m49_region", UN_M49, "Is it in {v}?", REGION_LABELS),
    Categories("un_subregion", "m49_subregion", UN_M49, "Is it in {v}?", REGION_LABELS),
    # Only some subregions have intermediate regions; other countries are in none of them.
    Categories("un_intermediate_region", "m49_intermediate_region", UN_M49, "Is it in {v}?", REGION_LABELS,
               missing_means_no=True),
]

# Wikidata continents are multi-valued (Russia, Turkey, Egypt, ...).
CONTINENT = [
    SetMembership("continent", "wd_continent", WIKIDATA, "Is any part of it in {v}?", normalize=CONTINENTS.get,
                  rule_note="Central America -> North America, Insular Oceania -> Oceania"),
]

WORLD_BANK_GROUPS = [
    Categories("world_bank_region", lambda t: t["wb_region"].str.strip(), WORLD_BANK,
               "Does the World Bank group it under {v}?", column_name="wb_region"),
    Single("income_high", "Does the World Bank classify it as high income?", "income", WORLD_BANK,
           "wb_income_level == 'High income'", income_is(lambda r: r == HIGH)),
    Single("income_upper_middle_or_high", "Does the World Bank classify it as upper-middle income or higher?",
           "income", WORLD_BANK, "wb_income_level in (Upper middle, High)", income_is(lambda r: r >= UPPER_MIDDLE)),
    Single("income_low", "Does the World Bank classify it as low income?", "income", WORLD_BANK,
           "wb_income_level == 'Low income'", income_is(lambda r: r == LOW)),
]

UN_STATUS = [
    Single("un_least_developed", "Is it on the UN's list of least developed countries?", "un_status", UN_M49,
           f"m49_least_developed == {M49_FLAG!r}", m49_flag("m49_least_developed")),
    Single("un_small_island_developing", "Is it a UN-listed small island developing state?", "un_status", UN_M49,
           f"m49_small_island_developing == {M49_FLAG!r}", m49_flag("m49_small_island_developing")),
    Single("un_developed", "Does the UN classify it as a developed country?", "un_status", UN_M49,
           f"m49_developed_developing == {DEVELOPED!r}",
           lambda bank: bank.table["m49_developed_developing"].eq(DEVELOPED)),
    Single("un_observer", "Is it a UN observer state rather than a full member?", "un_status", "pinned list",
           f"un_status == {OBSERVER!r}", lambda bank: bank.table["un_status"].eq(OBSERVER)),
]

FAMILIES = UN_REGIONS + CONTINENT + WORLD_BANK_GROUPS + UN_STATUS
