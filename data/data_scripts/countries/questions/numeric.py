"""Threshold questions over numeric features ("more than 10 million people?").

Each feature gets thresholds at round numbers near the median and the top /
bottom 25%, 10% and 5% (see qbank.grids). `step` is the rounding unit of a
feature (years, children, percent); without one, thresholds are 1, 2, 3, 5
times a power of ten.
"""

from qbank.families import Single, Thresholds, known

from .columns import FACTBOOK, WB_OR_WD, WIKIDATA, WORLD_BANK, fallback, mapped, parsed
from .parsing import KILOMETERS, LEADING_COUNT, METERS, YEARS, utc_offset

WD_COORDINATES = f"{WIKIDATA} (coordinate location)"
LOW_VOLTAGE_MAX = 150  # mains voltage clusters at 100-127 V and 220-240 V


def fmt_lat(x: float) -> str:
    return "the equator" if x == 0 else f"{abs(x):g}°{'N' if x > 0 else 'S'}"


def fmt_lon(x: float) -> str:
    return "the prime meridian" if x == 0 else f"{abs(x):g}°{'E' if x > 0 else 'W'}"


def fmt_utc(x: float) -> str:
    return "UTC" if x == 0 else f"UTC{x:+g}"


SIZE_AND_ECONOMY = [
    Thresholds("population", fallback("wb_population", "wd_population"), WB_OR_WD,
               "Does it have more than {x} people?", "Does it have fewer than {x} people?"),
    Thresholds("area", fallback("wb_surface_area_km2", "wd_area"), WB_OR_WD,
               "Is its total area more than {x} km²?", "Is its total area less than {x} km²?"),
    Thresholds("population_density", "wb_population_density", WORLD_BANK,
               "Does it have more than {x} people per km²?", "Does it have fewer than {x} people per km²?"),
    Thresholds("gdp", fallback("wb_gdp_usd", "wd_nominal_gdp"), WB_OR_WD,
               "Is its GDP more than ${x}?", "Is its GDP less than ${x}?"),
    Thresholds("gdp_per_capita", "wb_gdp_per_capita_usd", WORLD_BANK,
               "Is its GDP per person more than ${x}?", "Is its GDP per person less than ${x}?"),
    Thresholds("tourist_arrivals", "wb_tourist_arrivals", WORLD_BANK,
               "Does it get more than {x} international tourist visits a year?",
               "Does it get fewer than {x} international tourist visits a year?"),
    Thresholds("hdi", "wd_human_development_index", WIKIDATA,
               "Is its Human Development Index (HDI) above {x}?",
               "Is its Human Development Index (HDI) below {x}?", step=0.05),
]

PEOPLE = [
    Thresholds("life_expectancy", fallback("wb_life_expectancy", "wd_life_expectancy"), WB_OR_WD,
               "Is life expectancy there more than {x} years?",
               "Is life expectancy there less than {x} years?", step=1),
    Thresholds("fertility_rate", "wb_fertility_rate", WORLD_BANK,
               "Is the average number of children per woman more than {x}?",
               "Is the average number of children per woman less than {x}?", step=0.5),
    Thresholds("median_age", parsed("fb_median_age__total", YEARS), FACTBOOK,
               "Is the median age there more than {x} years?",
               "Is the median age there less than {x} years?", step=1),
    Thresholds("population_65_plus", "wb_population_65_plus_pct", WORLD_BANK,
               "Are more than {x}% of its people aged 65 or older?",
               "Are fewer than {x}% of its people aged 65 or older?", step=1),
    Thresholds("urban_population", "wb_urban_population_pct", WORLD_BANK,
               "Do more than {x}% of its people live in cities and towns?",
               "Do fewer than {x}% of its people live in cities and towns?", step=5),
    Thresholds("internet_users", "wb_internet_users_pct", WORLD_BANK,
               "Do more than {x}% of its people use the internet?",
               "Do fewer than {x}% of its people use the internet?", step=5),
]

# Coastline and World Heritage Sites only get upper-tail questions: their low
# end is 0 (landlocked; none listed), which "Is it landlocked?" covers better.
LAND = [
    Thresholds("forest_area", "wb_forest_area_pct", WORLD_BANK,
               "Is more than {x}% of its land covered by forest?",
               "Is less than {x}% of its land covered by forest?", step=5),
    Thresholds("coastline", parsed("fb_coastline", KILOMETERS), FACTBOOK,
               "Does it have more than {x} km of coastline?", lower=()),
    Thresholds("highest_point", parsed("fb_elevation__highest_point", METERS), FACTBOOK,
               "Is its highest point more than {x} m above sea level?",
               "Is its highest point less than {x} m above sea level?"),
    Thresholds("world_heritage_sites", parsed("fb_national_heritage__total_world_heritage_sites", LEADING_COUNT),
               FACTBOOK, "Does it have more than {x} UNESCO World Heritage Sites?", lower=()),
]

# Always including the equator / prime meridian / UTC.
POSITION = [
    Thresholds("latitude", "wd_latitude", WD_COORDINATES, "Is its center north of {x}?",
               "Is its center south of {x}?", step=5, fmt=fmt_lat, fixed=(0,)),
    Thresholds("longitude", "wd_longitude", WD_COORDINATES, "Is its center east of {x}?",
               "Is its center west of {x}?", step=10, fmt=fmt_lon, fixed=(0,)),
    Thresholds("capital_utc_offset", lambda t: mapped("fb_capital__time_difference", utc_offset)(t).astype("Float64"),
               FACTBOOK, "Is its capital's standard time ahead of {x}?",
               "Is its capital's standard time behind {x}?", step=1, fmt=fmt_utc, fixed=(0,)),
]

ELECTRICITY = [
    Single("mains_voltage_low", "Does it use 100–127 volt mains electricity (like the US)?", "mains_voltage",
           WIKIDATA, f"mains voltage < {LOW_VOLTAGE_MAX} V",
           lambda bank: known(bank.table["wd_mains_voltage"], lambda v: v < LOW_VOLTAGE_MAX)),
]

FAMILIES = SIZE_AND_ECONOMY + PEOPLE + LAND + POSITION + ELECTRICITY
