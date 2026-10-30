"""Merge the raw country sources into one wide feature table.

Reads everything under raw_data/countries/ and writes, to
processed_data/countries/:
  countries.csv  one row per pinned country, one column per raw feature
  columns.csv    a data dictionary: source, description and coverage per column

Features keep their original form (labels, numbers, Factbook text), they are
not turned into yes/no questions. Columns are prefixed by source:
  wd_   Wikidata          (multi-valued features joined with "; ")
  wb_   World Bank        (most recent available year)
  fb_   CIA World Factbook (cleaned text; year-series fields keep the latest year)
  m49_  UN M49 regions

Usage: uv run data_scripts/countries/build_features.py
"""

import csv
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common import RAW_DIR, ROOT, load_countries

OUT_DIR = ROOT / "processed_data" / "countries"
SEP = "; "
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# ---------------------------------------------------------------- Wikidata

# Properties that should have one value per country: use Wikidata's "truthy"
# semantics (preferred-rank statements win over normal-rank ones). Every
# other item property is a set (borders, memberships, ...) where all current
# statements are kept, since preferred rank is applied inconsistently there.
WD_SINGLE = {"P36", "P1622", "P610", "P1589", "P571", "P625", "P297"}
# Quantities: keep the latest value (by point in time) among truthy statements.
WD_QUANTITY = {"P2046", "P1082", "P2131", "P1081", "P2250", "P2884"}
# Nominal GDP is stated in assorted currencies; keep only USD (or unitless,
# which on Wikidata is in practice USD) so values are comparable.
WD_GDP_UNITS = {"United States dollar", "1"}


def wd_current(rows: list[dict]) -> list[dict]:
    """Drop deprecated statements and those with an end date in the past."""
    return [
        r for r in rows
        if not r["rank"].endswith("DeprecatedRank") and not (r.get("end") and r["end"][:10] < TODAY)
    ]


def wd_truthy(rows: list[dict]) -> list[dict]:
    preferred = [r for r in rows if r["rank"].endswith("PreferredRank")]
    return preferred or rows


def join_unique(values) -> str | None:
    values = sorted({v for v in values if v})
    return SEP.join(values) if values else None


def wd_date(value: str) -> str:
    # "1960-01-01T00:00:00Z" -> "1960-01-01"; keeps a leading "-" for BCE dates
    return value[: value.index("T")] if "T" in value else value


def wikidata_features() -> tuple[pd.DataFrame, dict]:
    features: dict[str, dict] = {}
    descriptions = {}
    country_qids = {c["qid"] for c in load_countries()}
    for path in sorted((RAW_DIR / "wikidata").glob("*.json")):
        name = path.stem
        rows = json.loads(path.read_text())["rows"]
        by_country: dict[str, list[dict]] = {}
        for r in rows:
            by_country.setdefault(r["country"], []).append(r)

        if name == "flag_colors":
            col = "wd_flag_colors"
            descriptions[col] = "Wikidata: colours of the flag (P163 -> P462)"
            for qid, rs in by_country.items():
                features.setdefault(qid, {})[col] = join_unique(r.get("valueLabel") for r in rs)
            continue

        pid, prop = name.split("_", 1)
        if pid == "P625":
            descriptions["wd_latitude"] = descriptions["wd_longitude"] = f"Wikidata: coordinate location ({pid})"
        else:
            descriptions[f"wd_{prop}"] = f"Wikidata: {prop.replace('_', ' ')} ({pid})"

        for qid, rs in by_country.items():
            rs = wd_current(rs)
            out = features.setdefault(qid, {})
            if pid in WD_QUANTITY:
                rs = wd_truthy(rs)
                if pid == "P2131":
                    rs = [r for r in rs if r.get("unitLabel") in WD_GDP_UNITS]
                if rs:
                    latest = max(rs, key=lambda r: r.get("pointInTime", ""))
                    out[f"wd_{prop}"] = float(latest["value"])
            elif pid == "P625":
                rs = wd_truthy(rs)
                if rs:
                    lon, lat = re.match(r"Point\((\S+) (\S+)\)", rs[0]["value"]).groups()
                    out["wd_latitude"], out["wd_longitude"] = float(lat), float(lon)
            elif pid == "P571":
                out[f"wd_{prop}"] = join_unique(wd_date(r["value"]) for r in wd_truthy(rs))
            else:
                if pid in WD_SINGLE:
                    rs = wd_truthy(rs)
                if pid == "P47":
                    # Borders also list organisations (EU, Arab League), seas,
                    # sub-regions and historical states; keep only our countries.
                    rs = [r for r in rs if r["value"] in country_qids]
                out[f"wd_{prop}"] = join_unique(r.get("valueLabel", r["value"]) for r in rs)

    df = pd.DataFrame.from_dict(features, orient="index")
    df.index.name = "qid"
    return df, descriptions


# -------------------------------------------------------------- World Bank


def worldbank_features() -> tuple[pd.DataFrame, dict]:
    wb_dir = RAW_DIR / "worldbank"
    meta = json.loads((wb_dir / "countries.json").read_text())["rows"]
    df = pd.DataFrame(meta).set_index("iso3")
    df = df[["region", "income_level", "lending_type", "capital", "latitude", "longitude"]]
    df[["latitude", "longitude"]] = df[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    df = df.add_prefix("wb_")
    descriptions = {c: f"World Bank country metadata: {c[3:].replace('_', ' ')}" for c in df.columns}

    for path in sorted(wb_dir.glob("*.json")):
        if path.stem == "countries":
            continue
        data = json.loads(path.read_text())
        col = f"wb_{path.stem}"
        df[col] = pd.Series({r["iso3"]: float(r["value"]) for r in data["rows"]})
        descriptions[col] = f"World Bank: {data['indicator_name']} ({data['indicator']}), most recent year"
    df.index.name = "iso3"
    return df, descriptions


# ---------------------------------------------------------------- Factbook

# Long prose or out-of-scope fields; everything else is kept.
FB_SKIP_SECTIONS = {"Terrorism", "Military and Security"}
FB_SKIP_FIELDS = {
    "Background", "Map references", "Constitution", "Executive branch",
    "Legislative branch", "Legislative branch - lower chamber",
    "Legislative branch - upper chamber", "Judicial branch", "Political parties",
    "Diplomatic representation in the US", "Diplomatic representation from the US",
    "Economic overview", "Broadcast media", "International environmental agreements",
}
# Fields / sub-fields present for fewer countries than this are dropped.
FB_MIN_COVERAGE = 100
YEAR_KEY = re.compile(r"^(.*\D)\s*((?:19|20)\d\d)$")


def clean_text(value) -> str:
    if isinstance(value, dict):
        value = value.get("text", " ".join(clean_text(v) for k, v in value.items() if k != "note"))
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value)))
    return re.sub(r"\s+", " ", text).strip()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def factbook_entry(entry: dict) -> dict[str, tuple[str, str]]:
    """Flatten one Factbook file to {column: (value, description)}."""
    out = {}
    for section, fields in entry.items():
        if section in FB_SKIP_SECTIONS:
            continue
        for field, value in fields.items():
            if field in FB_SKIP_FIELDS:
                continue
            base = f"fb_{slug(field)}"
            if base in out or any(k.startswith(base + "__") for k in out):
                continue  # same field repeated in another section (e.g. Climate)
            desc = f"Factbook: {section} > {field}"
            if not isinstance(value, dict) or set(value) <= {"text", "note"}:
                out[base] = (clean_text(value), desc)
                continue
            subs = {k: v for k, v in value.items() if k != "note"}
            # Year-series sub-fields ("Exports 2024", "Exports 2023", ...) collapse
            # to the latest year in the field's own column.
            years = {m.group(2): k for k in subs if (m := YEAR_KEY.match(k))}
            if years:
                out[base] = (clean_text(subs[years[max(years)]]), desc + " (latest year)")
            for sub, sub_value in subs.items():
                if sub in years.values():
                    continue
                # Some entries nest the main value under the field's own name
                # (Languages > Languages); others store it as plain text.
                col = base if slug(sub) == slug(field) else f"{base}__{slug(sub)}"
                out[col] = (clean_text(sub_value), desc if col == base else f"{desc} > {sub.strip()}")
    return {k: v for k, v in out.items() if v[0]}


def merge_entries(parts: dict[str, dict]) -> dict:
    """Combine split entries (Palestine = West Bank + Gaza Strip) column by column."""
    names = {"we": "West Bank", "gz": "Gaza Strip"}
    merged = {}
    for col in {c for p in parts.values() for c in p}:
        vals = {code: p[col] for code, p in parts.items() if col in p}
        texts = {v[0] for v in vals.values()}
        value = texts.pop() if len(texts) == 1 else " | ".join(f"{names.get(c, c)}: {v[0]}" for c, v in vals.items())
        merged[col] = (value, next(iter(vals.values()))[1])
    return merged


def factbook_features() -> tuple[pd.DataFrame, dict]:
    fb_dir = RAW_DIR / "factbook"
    rows, descriptions = {}, {}
    for country in load_countries():
        parts = {
            code: factbook_entry(json.loads((fb_dir / f"{code}.json").read_text()))
            for code in country["fips"].split()
        }
        entry = parts[next(iter(parts))] if len(parts) == 1 else merge_entries(parts)
        rows[country["iso3"]] = {col: v for col, (v, _) in entry.items()}
        for col, (_, desc) in entry.items():
            descriptions.setdefault(col, desc)

    df = pd.DataFrame.from_dict(rows, orient="index")
    df = df.loc[:, df.notna().sum() >= FB_MIN_COVERAGE]
    df = df[sorted(df.columns)]
    df.index.name = "iso3"
    return df, {c: descriptions[c] for c in df.columns}


# ------------------------------------------------------------------ UN M49

M49_COLUMNS = {
    "Region Name": "m49_region",
    "Sub-region Name": "m49_subregion",
    "Intermediate Region Name": "m49_intermediate_region",
    "M49 Code": "m49_code",
    "Least Developed Countries (LDC)": "m49_least_developed",
    "Land Locked Developing Countries (LLDC)": "m49_landlocked_developing",
    "Small Island Developing States (SIDS)": "m49_small_island_developing",
    "Developed / Developing Countries": "m49_developed_developing",
}


def m49_features() -> tuple[pd.DataFrame, dict]:
    with open(RAW_DIR / "un_m49" / "m49.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    df = pd.DataFrame(rows).set_index("ISO-alpha3 Code")[list(M49_COLUMNS)].rename(columns=M49_COLUMNS)
    df = df.replace("", None)
    df.index.name = "iso3"
    return df, {new: f"UN M49: {old}" for old, new in M49_COLUMNS.items()}


# --------------------------------------------------------------- overrides

OVERRIDES_CSV = Path(__file__).with_name("overrides.csv")


def apply_overrides(table: pd.DataFrame) -> pd.DataFrame:
    """Replace known-bad source values with hand corrections from overrides.csv."""
    with open(OVERRIDES_CSV, newline="") as f:
        overrides = list(csv.DictReader(f))
    table = table.set_index("iso3")
    for o in overrides:
        if o["iso3"] not in table.index or o["column"] not in table.columns:
            raise KeyError(f"override for unknown iso3/column: {o['iso3']} {o['column']}")
        before = table.at[o["iso3"], o["column"]]
        table.at[o["iso3"], o["column"]] = o["value"]
        print(f"override {o['iso3']}.{o['column']}: {before!r} -> {o['value']!r}")
    return table.reset_index()


# -------------------------------------------------------------------- main


def main() -> None:
    base = pd.DataFrame(load_countries())
    base = base[["iso3", "qid", "fips", "name", "un_status"]]
    descriptions = {
        "iso3": "ISO 3166-1 alpha-3 code",
        "qid": "Wikidata item id",
        "fips": "FIPS 10-4 / GEC code (CIA Factbook file name)",
        "name": "Common English name",
        "un_status": "UN member or observer state",
    }

    wd, wd_desc = wikidata_features()
    table = base.join(wd, on="qid")
    for frame, desc in (worldbank_features(), factbook_features(), m49_features()):
        table = table.join(frame, on="iso3")
        wd_desc |= desc
    descriptions |= wd_desc
    table = apply_overrides(table)
    table = table.sort_values("name").reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "countries.csv", index=False)

    coverage = table.notna().sum()
    columns = pd.DataFrame({
        "column": table.columns,
        "source": [c.split("_", 1)[0] if c not in base.columns else "base" for c in table.columns],
        "description": [descriptions.get(c, "") for c in table.columns],
        "non_null": [int(coverage[c]) for c in table.columns],
    })
    columns.to_csv(OUT_DIR / "columns.csv", index=False)

    print(f"{len(table)} countries x {len(table.columns)} columns -> {OUT_DIR.relative_to(ROOT)}/countries.csv")
    print(columns.groupby("source")["column"].count().to_string())


if __name__ == "__main__":
    main()
