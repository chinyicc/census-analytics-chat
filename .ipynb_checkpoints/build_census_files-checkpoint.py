"""build_census_files.py - Phase 1: build data/canada_census_2021.csv and data/usa_census_2021.csv.

The course gave us synthetic practice files (raw/*_synthetic.csv) that already hold
the 15 schema columns. Rebuilding them from Statistics Canada / U.S. Census Bureau
downloads is not required, so this script:
  1. reads the raw files with area_code as text (keeps US leading zeros),
  2. puts the columns in the exact schema order,
  3. checks / fills median_household_income_usd from the CAD income and one yearly rate,
  4. writes the two files the rest of the project uses.

Usage:
    python build_census_files.py
    python build_census_files.py --cad-per-usd 1.3415
"""
import argparse
from pathlib import Path

import pandas as pd

SCHEMA = [
    "country", "region", "area_code", "area_name", "population", "land_area_km2",
    "pop_density", "median_age", "pct_age_65_plus", "median_household_income",
    "median_household_income_usd", "pct_bachelor_or_higher", "unemployment_rate",
    "avg_household_size", "pct_foreign_born",
]

# CAD per 1 USD: Bank of Canada annual average exchange rate for 2020 (income reference year of
# the 2021 census). It is also the ratio found on every Canadian row of the course files.
DEFAULT_CAD_PER_USD = 1.3415

SOURCES = {
    "canada": ("raw/canada_census_2021_synthetic.csv", "data/canada_census_2021.csv"),
    "usa": ("raw/usa_census_2021_synthetic.csv", "data/usa_census_2021.csv"),
}


def build(country: str, src: str, dst: str, cad_per_usd: float) -> pd.DataFrame:
    df = pd.read_csv(src, dtype={"area_code": str})
    missing = [c for c in SCHEMA if c not in df.columns and c != "median_household_income_usd"]
    if missing:
        raise SystemExit(f"{src}: missing columns {missing}")

    rate = cad_per_usd if country == "canada" else 1.0
    usd = (df["median_household_income"] / rate).round(0)
    if "median_household_income_usd" not in df.columns:
        df["median_household_income_usd"] = usd
    else:
        # fill any gap where the CAD value exists but the USD one does not
        df["median_household_income_usd"] = df["median_household_income_usd"].fillna(usd)

    df = df[SCHEMA]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"{dst}: {len(df)} rows, {len(df.columns)} columns (rate used: {rate} CAD/USD)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad-per-usd", type=float, default=DEFAULT_CAD_PER_USD)
    args = ap.parse_args()
    for country, (src, dst) in SOURCES.items():
        build(country, src, dst, args.cad_per_usd)


if __name__ == "__main__":
    main()
