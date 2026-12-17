"""test_census_ml.py - compare census_ml.py with scikit-learn on the same data.

Rules (section 7 of the brief):
  * linear regression (normal equation): R² must match scikit-learn to 4 decimals
  * KMeans: our inertia within 2 % of KMeans(n_clusters=k, n_init=10, random_state=seed)
Reads the CSVs directly (no Kafka).  Usage: python test_census_ml.py
"""
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score as sk_r2

import census_ml as ml

FILES = {"canada": "data/canada_census_2021.csv", "usa": "data/usa_census_2021.csv"}
REG = {"target": "median_household_income_usd",
       "features": ["pct_bachelor_or_higher", "median_age", "unemployment_rate"]}
KM = {"features": ["median_household_income_usd", "pct_bachelor_or_higher"], "k": 4}
SEED = 42

results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


for country, path in FILES.items():
    df = pd.read_csv(path, dtype={"area_code": str})

    # ---------------------------------------------------------------- linear regression
    cols = [REG["target"]] + REG["features"]
    d = df.dropna(subset=cols)
    print(f"\n[{country}] regression {REG['target']} ~ {REG['features']} "
          f"({len(df) - len(d)} rows dropped for missing values)")
    X, y = d[REG["features"]].to_numpy(), d[REG["target"]].to_numpy()
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, test_size=0.2, seed=SEED)

    b0, b = ml.fit_linear_regression(X_tr, y_tr)
    ours_train = ml.r2_score(y_tr, ml.predict(X_tr, b0, b))
    ours_test = ml.r2_score(y_te, ml.predict(X_te, b0, b))

    sk = LinearRegression().fit(X_tr, y_tr)        # same split, so the same rows
    sk_train = sk_r2(y_tr, sk.predict(X_tr))
    sk_test = sk_r2(y_te, sk.predict(X_te))

    report(f"{country} R² train", round(ours_train, 4) == round(sk_train, 4),
           f"ours {ours_train:.4f}  sklearn {sk_train:.4f}")
    report(f"{country} R² test", round(ours_test, 4) == round(sk_test, 4),
           f"ours {ours_test:.4f}  sklearn {sk_test:.4f}")
    report(f"{country} coefficients", np.allclose(b, sk.coef_, rtol=1e-6) and np.isclose(b0, sk.intercept_),
           f"ours {np.round(b, 2)}  sklearn {np.round(sk.coef_, 2)}")
    print(f"      RMSE test {ml.rmse(y_te, ml.predict(X_te, b0, b)):.1f} USD")

    # ---------------------------------------------------------------- KMeans
    d = df.dropna(subset=KM["features"])
    Xs, _, _ = ml.zscore(d[KM["features"]].to_numpy())
    print(f"[{country}] KMeans k={KM['k']} on {KM['features']} (z-scores, {len(d)} rows)")
    _, _, ours_inertia = ml.kmeans(Xs, KM["k"], seed=SEED)
    sk_inertia = KMeans(n_clusters=KM["k"], n_init=10, random_state=SEED).fit(Xs).inertia_
    gap = abs(ours_inertia - sk_inertia) / sk_inertia
    report(f"{country} KMeans inertia", gap <= 0.02,
           f"ours {ours_inertia:.3f}  sklearn {sk_inertia:.3f}  gap {gap:.2%}")

    # elbow sanity: inertia must go down as k goes up
    ebk = ml.elbow(Xs)
    mono = all(ebk[k] >= ebk[k + 1] - 1e-9 for k in range(2, 8))
    report(f"{country} elbow decreasing", mono,
           "inertia_by_k " + ", ".join(f"{k}:{v:.1f}" for k, v in ebk.items())
           + f"  -> elbow rule picks k={ml.pick_elbow(ebk)}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
