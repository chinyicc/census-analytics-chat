"""check_census_files.py - Phase 1: check both census CSVs against the shared schema.

For each file it prints: the columns compared with the schema, the number of rows,
duplicate area_code values, missing values per column, and percentages outside 0-100.
Exit code 1 if a real error is found (wrong columns, duplicates, bad percentages).
Missing income / unemployment cells are reported as warnings: they are expected
(the course left a few empty on purpose) and the ML code drops them.

Usage:  python check_census_files.py [file ...]
"""
import sys

import pandas as pd

SCHEMA = [
    "country", "region", "area_code", "area_name", "population", "land_area_km2",
    "pop_density", "median_age", "pct_age_65_plus", "median_household_income",
    "median_household_income_usd", "pct_bachelor_or_higher", "unemployment_rate",
    "avg_household_size", "pct_foreign_born",
]
PCT_COLUMNS = ["pct_age_65_plus", "pct_bachelor_or_higher", "unemployment_rate", "pct_foreign_born"]
EXPECTED = {"data/canada_census_2021.csv": ("Canada", 292), "data/usa_census_2021.csv": ("USA", 600)}


def check(path: str) -> int:
    errors = 0
    print(f"=== {path} ===")
    df = pd.read_csv(path, dtype={"area_code": str})

    # 1. columns, in order
    cols = list(df.columns)
    if cols == SCHEMA:
        print(f"columns: OK ({len(cols)} columns, same order as the schema)")
    else:
        errors += 1
        print("columns: ERROR")
        for i in range(max(len(cols), len(SCHEMA))):
            got = cols[i] if i < len(cols) else "-"
            want = SCHEMA[i] if i < len(SCHEMA) else "-"
            flag = "" if got == want else "   <-- differs"
            print(f"  {i:2d}  {got:30s} {want:30s}{flag}")

    # 2. rows
    country, n_expected = EXPECTED.get(path, (None, None))
    msg = f"rows: {len(df)}"
    if n_expected is not None and len(df) != n_expected:
        msg += f"  WARNING: expected {n_expected}"
    print(msg)
    if country and "country" in df and set(df["country"].unique()) != {country}:
        errors += 1
        print(f"country: ERROR values {sorted(df['country'].unique())}, expected only {country}")

    # 3. duplicates
    dups = df[df["area_code"].duplicated(keep=False)]["area_code"].unique()
    if len(dups):
        errors += 1
        print(f"duplicate area_code: ERROR {len(dups)} -> {list(dups)[:10]}")
    else:
        print("duplicate area_code: none")
    if country == "USA":
        bad = df[df["area_code"].str.len() != 5]
        if len(bad):
            errors += 1
            print(f"area_code: ERROR {len(bad)} US codes are not 5 digits (leading zeros lost?)")
        else:
            print("area_code: all US codes have 5 digits (leading zeros kept)")

    # 4. missing values
    na = df.isna().sum()
    na = na[na > 0]
    if na.empty:
        print("missing values: none")
    else:
        print("missing values (WARNING, handled later by dropping rows in the ML tools):")
        for col, n in na.items():
            print(f"  {col:30s} {n}")

    # 5. percentages outside 0-100
    for col in PCT_COLUMNS:
        out = df[(df[col] < 0) | (df[col] > 100)]
        if len(out):
            errors += 1
            print(f"{col}: ERROR {len(out)} values outside 0-100")
    if not any(((df[c] < 0) | (df[c] > 100)).any() for c in PCT_COLUMNS):
        print(f"percentages 0-100: OK ({', '.join(PCT_COLUMNS)})")

    # bonus sanity: density = population / land area
    # (1 % tolerance: land_area_km2 is rounded to 0.1 km2, so small areas drift a little)
    dens = df["population"] / df["land_area_km2"]
    off = (dens - df["pop_density"]).abs() > 0.01 * df["pop_density"].abs() + 0.01
    print(f"pop_density = population / land_area_km2: {'OK' if not off.any() else f'{off.sum()} rows differ'}")

    print(f"result: {'NO ERRORS' if errors == 0 else f'{errors} ERROR(S)'}\n")
    return errors


def main():
    paths = sys.argv[1:] or list(EXPECTED)
    total = sum(check(p) for p in paths)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
