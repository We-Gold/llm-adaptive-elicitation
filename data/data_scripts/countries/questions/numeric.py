import pandas as pd

from qbank.families import Single, Thresholds, known

from .columns import FACTBOOK, WB_OR_WD, WIKIDATA, WORLD_BANK, ColumnFn, fallback, mapped, parsed
from .parsing import (KILOMETERS, LEADING_COUNT, LITERS, METERS, PER_1000, PERCENT, SQ_KM, SQ_KM_MILLIONS, YEARS,
                      fb_number, utc_offset)

WD_COORDINATES = f"{WIKIDATA} (coordinate location)"
LOW_VOLTAGE_MAX = 150  # mains voltage clusters at 100-127 V and 220-240 V


# Read electricity generation shares (% of installed capacity) from these Factbook columns. The Factbook
# lists only the sources a country has, so a missing source counts as 0% for countries that list any
GENERATION = "fb_electricity_generation_sources__"
GENERATION_SOURCES = ["fossil_fuels", "hydroelectricity", "solar", "wind", "nuclear", "biomass_and_waste",
                      "geothermal", "tide_and_wave"]


def generation_share(source: str) -> ColumnFn:
    """Build a column function for one source's share of generation capacity, 0% if a country lists others only."""

    def column(table: pd.DataFrame) -> pd.Series:
        """Return the source's share, reading a missing share as 0% where the country lists other sources."""

        # Find the countries that list any generation source
        listed = [GENERATION + name for name in GENERATION_SOURCES if GENERATION + name in table]
        lists_any = table[listed].notna().any(axis=1)

        share = fb_number(table[GENERATION + source], PERCENT)

        return share.mask(share.isna() & lists_any, 0.0)

    return column


def sq_km(series: pd.Series) -> pd.Series:
    """Parse Factbook areas such as "39,960 sq km" or "1.284 million sq km" into km²."""

    millions = fb_number(series, SQ_KM_MILLIONS) * 1e6

    return millions.combine_first(fb_number(series, SQ_KM))


def water_share(table: pd.DataFrame) -> pd.Series:
    """Compute water as a percentage of total area (unknown where the total rounds to 0, i.e. Vatican City)."""

    total = sq_km(table["fb_area__total"])

    return 100 * sq_km(table["fb_area__water"]) / total.mask(total == 0)


def fmt_lat(degrees: float) -> str:
    """Word a latitude threshold for question text: 0 -> "the equator", -10 -> "10°S"."""
    return "the equator" if degrees == 0 else f"{abs(degrees):g}°{'N' if degrees > 0 else 'S'}"


def fmt_lon(degrees: float) -> str:
    """Word a longitude threshold for question text: 0 -> "the prime meridian", -10 -> "10°W"."""
    return "the prime meridian" if degrees == 0 else f"{abs(degrees):g}°{'E' if degrees > 0 else 'W'}"


def fmt_utc(hours: float) -> str:
    """Word a UTC offset threshold for question text: 0 -> "UTC", 5.5 -> "UTC+5.5"."""
    return "UTC" if hours == 0 else f"UTC{hours:+g}"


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
    Thresholds("unemployment", parsed("fb_unemployment_rate", PERCENT), FACTBOOK,
               "Is its unemployment rate above {x}%?", "Is its unemployment rate below {x}%?", step=1),
    Thresholds("inflation", parsed("fb_inflation_rate_consumer_prices", PERCENT), FACTBOOK,
               "Were consumer prices rising by more than {x}% a year recently?",
               "Were consumer prices rising by less than {x}% a year recently?", fixed=(0,)),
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
    Thresholds("population_growth", parsed("fb_population_growth_rate", PERCENT), FACTBOOK,
               "Is its population growing by more than {x}% a year?",
               "Is its population growing by less than {x}% a year?", step=0.5, fixed=(0,)),
    Thresholds("net_migration", parsed("fb_net_migration_rate", PER_1000), FACTBOOK,
               "Is its net migration above {x} people per 1,000 a year?",
               "Is its net migration below {x} people per 1,000 a year?", step=1, fixed=(0,)),
    Thresholds("obesity", parsed("fb_obesity_adult_prevalence_rate", PERCENT), FACTBOOK,
               "Are more than {x}% of its adults obese?", "Are fewer than {x}% of its adults obese?", step=5),
    Thresholds("alcohol", parsed("fb_alcohol_consumption_per_capita__total", LITERS), FACTBOOK,
               "Do people there drink more than {x} liters of pure alcohol per person a year?",
               "Do people there drink less than {x} liters of pure alcohol per person a year?", step=1),
]

# Ask only upper-tail questions about coastline and World Heritage Sites: their low end is 0
# (landlocked; none listed), which "Is it landlocked?" covers better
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
    Thresholds("agricultural_land", "wb_agricultural_land_pct", WORLD_BANK,
               "Is more than {x}% of its land used for farming?",
               "Is less than {x}% of its land used for farming?", step=5),
    Thresholds("water_area", water_share, FACTBOOK,
               "Is more than {x}% of its total area water (lakes, rivers, ...)?", lower=()),
    Thresholds("mean_elevation", parsed("fb_elevation__mean_elevation", METERS), FACTBOOK,
               "Is its average elevation more than {x} m?", "Is its average elevation less than {x} m?"),
    Single("below_sea_level", "Is its lowest point below sea level?", "lowest_point", FACTBOOK,
           "lowest point < 0 m",
           lambda bank: known(fb_number(bank.table["fb_elevation__lowest_point"], METERS), lambda meters: meters < 0)),
]

# Always include the equator / prime meridian / UTC as thresholds
POSITION = [
    Thresholds("latitude", "wd_latitude", WD_COORDINATES, "Is its center north of {x}?",
               "Is its center south of {x}?", step=5, fmt=fmt_lat, fixed=(0,)),
    Thresholds("longitude", "wd_longitude", WD_COORDINATES, "Is its center east of {x}?",
               "Is its center west of {x}?", step=10, fmt=fmt_lon, fixed=(0,)),
    Thresholds("capital_utc_offset",
               lambda table: mapped("fb_capital__time_difference", utc_offset)(table).astype("Float64"),
               FACTBOOK, "Is its capital's standard time ahead of {x}?",
               "Is its capital's standard time behind {x}?", step=1, fmt=fmt_utc, fixed=(0,)),
]

ELECTRICITY = [
    Single("mains_voltage_low", "Does it use 100–127 volt mains electricity (like the US)?", "mains_voltage",
           WIKIDATA, f"mains voltage < {LOW_VOLTAGE_MAX} V",
           lambda bank: known(bank.table["wd_mains_voltage"], lambda volts: volts < LOW_VOLTAGE_MAX)),
]

# Ask only upper-tail questions about railways and ports (the low end is "none"), and read a missing
# Factbook railways entry as having no railways
TRANSPORT = [
    Single("has_railways", "Does it have a railway network?", "railways", FACTBOOK,
           "fb_railways__total is listed", lambda bank: bank.table["fb_railways__total"].notna()),
    Thresholds("railways", parsed("fb_railways__total", KILOMETERS), FACTBOOK,
               "Does it have more than {x} km of railways?", lower=()),
    Thresholds("airports", parsed("fb_airports", LEADING_COUNT), FACTBOOK,
               "Does it have more than {x} airports?", "Does it have fewer than {x} airports?"),
    Thresholds("ports", parsed("fb_ports__total_ports", LEADING_COUNT), FACTBOOK,
               "Does it have more than {x} seaports?", lower=()),
]

ENERGY_SOURCES = [
    Thresholds("fossil_power", generation_share("fossil_fuels"), FACTBOOK,
               "Does more than {x}% of its power capacity run on fossil fuels?",
               "Does less than {x}% of its power capacity run on fossil fuels?", step=5),
    Thresholds("hydro_power", generation_share("hydroelectricity"), FACTBOOK,
               "Is more than {x}% of its power capacity hydroelectric?", lower=(), step=5),
    Thresholds("solar_power", generation_share("solar"), FACTBOOK,
               "Is more than {x}% of its power capacity solar?", lower=(), step=5),
    Thresholds("wind_power", generation_share("wind"), FACTBOOK,
               "Is more than {x}% of its power capacity wind?", lower=(), step=5),
]

# Collect the threshold questions over numeric features ("more than 10 million people?"), at round numbers
# near the median and the top / bottom 25%, 10% and 5% (see qbank.grids)
FAMILIES = SIZE_AND_ECONOMY + PEOPLE + LAND + POSITION + ELECTRICITY + TRANSPORT + ENERGY_SOURCES
