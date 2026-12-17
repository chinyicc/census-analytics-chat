"""verify_numbers.py - check a chart's numbers in pandas against the CSV files (question E3,
and the "Numbers correct?" column of the Phase 7 table).

    python verify_numbers.py charts/q_xxxxxxxx_bar.csv --metric median_age --agg mean --topic both
    python verify_numbers.py --linreg --topic usa --target median_household_income_usd --features pct_bachelor_or_higher

For a query chart: recomputes the groupby straight from data/*.csv and compares with the chart CSV.
For a regression: refits with scikit-learn on the same split and prints R² (should equal the tool's).
"""
import argparse

import numpy as np
import pandas as pd

FILES = {"canada": ["data/canada_census_2021.csv"], "usa": ["data/usa_census_2021.csv"],
         "both": ["data/canada_census_2021.csv", "data/usa_census_2021.csv"]}


def load(topic):
    return pd.concat([pd.read_csv(f, dtype={"area_code": str}) for f in FILES[topic]], ignore_index=True)


def check_query(args):
    df = load(args.topic).dropna(subset=[args.metric])
    keys = ["country"] if args.group_by == "country" else ["country", "region"]
    expected = (df.groupby(keys)[args.metric].agg(args.agg).rename("pandas").reset_index())
    expected["group"] = expected[keys[-1]]
    chart = pd.read_csv(args.chart_csv)
    merged = chart.merge(expected[["group", "pandas"]], on="group", how="left")
    merged["match"] = np.isclose(merged["value"], merged["pandas"], atol=1e-3)
    print(f"pandas: df.groupby({keys})['{args.metric}'].{args.agg}()")
    print(merged[["group", "country", "value", "pandas", "match"]].to_string(index=False))
    print(f"\nall values match: {merged['match'].all()}")


def check_linreg(args):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    import census_ml as ml
    feats = args.features.split(",")
    df = load(args.topic).dropna(subset=[args.target] + feats)
    X, y = df[feats].to_numpy(float), df[args.target].to_numpy(float)
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, 0.2, 42)
    m = LinearRegression().fit(X_tr, y_tr)
    print(f"sklearn on the same split: intercept {m.intercept_:.4f}, coefs {np.round(m.coef_, 4)}")
    print(f"R² train {r2_score(y_tr, m.predict(X_tr)):.4f}  R² test {r2_score(y_te, m.predict(X_te)):.4f}")


ap = argparse.ArgumentParser()
ap.add_argument("chart_csv", nargs="?")
ap.add_argument("--topic", default="both", choices=list(FILES))
ap.add_argument("--metric", default="median_age")
ap.add_argument("--agg", default="mean")
ap.add_argument("--group-by", default="region")
ap.add_argument("--linreg", action="store_true")
ap.add_argument("--target", default="median_household_income_usd")
ap.add_argument("--features", default="pct_bachelor_or_higher")
a = ap.parse_args()
check_linreg(a) if a.linreg else check_query(a)
