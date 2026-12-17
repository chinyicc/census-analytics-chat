"""census_mcp_server.py - MCP server "census-analytics".

Consumes the Kafka topics census.canada and census.usa, keeps one DataFrame per topic in
memory, and offers five tools:
    list_topics, query_census, run_linear_regression, run_kmeans, plot_chart
Charts are drawn with seaborn (bar, box, histogram, scatter, regression, heatmap).
The algorithms are our own (census_ml.py); scikit-learn is never used here.

Rules followed (section 5 of the brief):
 1. seaborn charts with axis units, a title and a source line (topic + offsets)
 2. dataset_id = short hash of tool name + arguments + topic offsets (prefix q_, lr_, km_)
 3. errors are returned as results with tool_error(...), never raised
 4. results keep the key chart_path (hidden from the model by the host) + data_path
 5. logging goes to stderr only (stdout belongs to the MCP connection)
 6. linear regression and KMeans come from census_ml.py
 7. Kafka is the source; --offline-dir is only for tests and says "csv-offline"

Usage:
    python census_mcp_server.py                                   # Kafka at localhost:9092
    python census_mcp_server.py --offline-dir data                # tests without Kafka
    python census_mcp_server.py --knowledge census_schema.md --charts-dir charts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import textwrap
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # no window: we only save PNG files
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import seaborn as sns                    # noqa: E402

import census_ml as ml                   # noqa: E402  our own algorithms

try:                                      # MCP Python SDK 2.x (same import as the tutorial)
    from mcp.server import MCPServer
except ImportError:                       # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

# --------------------------------------------------------------------------- set-up
logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="%(asctime)s census-mcp %(levelname)s %(message)s")
log = logging.getLogger("census-mcp")

server = MCPServer("census-analytics")

CONFIG = {
    "bootstrap": "localhost:9092",
    "offline_dir": None,
    "charts_dir": Path("charts"),
    "knowledge": Path("census_schema.md"),
}

TOPICS = {"canada": "census.canada", "usa": "census.usa"}
OFFLINE_FILES = {"canada": "canada_census_2021.csv", "usa": "usa_census_2021.csv"}
CHART_TYPES = ["bar", "box", "histogram", "scatter", "regression", "heatmap"]

# M3: set to False once to see KMeans without z-scores, then put it back to True.
SCALE_FEATURES = True

UNITS = {
    "population": "persons",
    "land_area_km2": "km²",
    "pop_density": "people per km²",
    "median_age": "years",
    "pct_age_65_plus": "%",
    "median_household_income": "local currency, CAD or USD",
    "median_household_income_usd": "USD",
    "pct_bachelor_or_higher": "%",
    "unemployment_rate": "%",
    "avg_household_size": "persons",
    "pct_foreign_born": "%",
}
NUMERIC = list(UNITS)

DATA: dict[str, pd.DataFrame] = {}        # "canada" / "usa" -> rows (duplicates removed)
PROV: dict[str, dict] = {}                # "canada" / "usa" -> provenance of the last read
RESULTS: dict[str, dict] = {}             # dataset_id -> stored result (+ the rows behind it)

sns.set_theme(style="whitegrid")          # one theme for all six charts


# --------------------------------------------------------------------------- helpers
def tool_error(message: str) -> str:
    """Errors are results, not exceptions (rule 3)."""
    log.warning("tool error: %s", message)
    return json.dumps({"error": message})


def ok(payload: dict) -> str:
    return json.dumps(payload, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80]


def unit_label(col: str) -> str:
    return f"{col} ({UNITS[col]})" if col in UNITS else col


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


# --------------------------------------------------------------------------- Kafka loading
def read_topic(topic: str, bootstrap: str = "localhost:9092", timeout: float = 10.0):
    """Read every message of a one-partition topic from the first offset.
    Returns (DataFrame without duplicates, first_offset, last_offset, messages_read)."""
    from confluent_kafka import Consumer, TopicPartition

    consumer = Consumer({"bootstrap.servers": bootstrap,
                         "group.id": f"census-mcp-{uuid.uuid4()}",   # fresh group each time
                         "enable.auto.commit": False,
                         "socket.timeout.ms": int(timeout * 1000)})
    try:
        low, high = consumer.get_watermark_offsets(TopicPartition(topic, 0), timeout=timeout)
        consumer.assign([TopicPartition(topic, 0, low)])                # start at the first offset
        rows, offsets, seen = [], [], 0
        while seen < high - low:
            msg = consumer.poll(timeout)
            if msg is None:                                              # nothing more: do not hang
                break
            seen += 1
            if msg.error():                                              # skip broken messages
                log.warning("%s: skipped message with error %s", topic, msg.error())
                continue
            rows.append(json.loads(msg.value()))
            offsets.append(msg.offset())
    finally:
        consumer.close()

    df = pd.DataFrame(rows)
    n_read = len(df)
    if n_read:
        df["area_code"] = df["area_code"].astype(str)
        df = df.drop_duplicates(subset="area_code", keep="last").reset_index(drop=True)
    first = min(offsets) if offsets else None
    last = max(offsets) if offsets else None
    return df, first, last, n_read


def _read_offline(key: str):
    path = Path(CONFIG["offline_dir"]) / OFFLINE_FILES[key]
    df = pd.read_csv(path, dtype={"area_code": str})
    df["schema_version"] = 1
    df["source_file"] = path.name
    return df, 0, len(df) - 1, len(df)


def load_topics(refresh: bool = False) -> str | None:
    """Fill DATA and PROV. Returns an error message, or None when both topics are loaded."""
    if DATA and not refresh:
        return None
    for key, topic in TOPICS.items():
        try:
            if CONFIG["offline_dir"]:
                df, first, last, n_read = _read_offline(key)
                source = "csv-offline"
            else:
                df, first, last, n_read = read_topic(topic, CONFIG["bootstrap"])
                source = "kafka"
        except Exception as exc:                                         # noqa: BLE001
            log.error("could not read %s: %s", topic, exc)
            if CONFIG["offline_dir"]:
                return f"Could not read the offline CSV for {topic}: {exc}"
            return (f"Kafka is not reachable at {CONFIG['bootstrap']}. Is the broker running? "
                    f"(docker start census-kafka)  [{type(exc).__name__}]")
        if df.empty:
            return f"Topic {topic} is empty. Run: python produce_census.py --file data/{OFFLINE_FILES[key]} --topic {topic}"
        for col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        DATA[key] = df
        PROV[key] = {"topic": topic, "offsets": [first, last], "source": source,
                     "rows": len(df), "messages_read": n_read,
                     "duplicates_removed": n_read - len(df),
                     "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        log.info("loaded %s: %d messages, %d unique rows, offsets %s-%s (%s)",
                 topic, n_read, len(df), first, last, source)
    return None


def source_of(topic: str):
    if topic == "both":
        return [_src(PROV["canada"]), _src(PROV["usa"])]
    return _src(PROV[topic])


def _src(p):
    return {"topic": p["topic"], "offsets": p["offsets"], "source": p["source"]}


def source_line(src) -> str:
    srcs = src if isinstance(src, list) else [src]
    parts = [f"{s['topic']} offsets {s['offsets'][0]}–{s['offsets'][1]}" for s in srcs]
    return f"Source: {'; '.join(parts)} ({srcs[0]['source']}) · synthetic practice data"


def frame_for(topic: str) -> pd.DataFrame:
    if topic == "both":
        return pd.concat([DATA["canada"], DATA["usa"]], ignore_index=True)
    return DATA[topic].copy()


def make_id(prefix: str, tool: str, args: dict, topic: str) -> str:
    """Rule 2: same tool + same arguments + same offsets -> same ID."""
    keys = ["canada", "usa"] if topic == "both" else [topic]
    offsets = {k: PROV[k]["offsets"] for k in keys}
    blob = json.dumps({"tool": tool, "args": args, "offsets": offsets}, sort_keys=True, default=str)
    return f"{prefix}{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


# ------------------------------------------------------------------- argument checks
def check_topic(topic) -> str | None:
    if topic not in ("canada", "usa", "both"):
        return f"Unknown topic '{topic}'. Use one of: canada, usa, both."
    return None


def as_list(features) -> list[str]:
    if features is None:
        return []
    if isinstance(features, str):
        try:
            parsed = json.loads(features)
            if isinstance(parsed, list):
                return [str(f).strip() for f in parsed]
        except json.JSONDecodeError:
            pass
        return [f.strip() for f in features.split(",") if f.strip()]
    return [str(f).strip() for f in features]


def check_columns(cols: list[str]) -> str | None:
    bad = [c for c in cols if c not in NUMERIC]
    if bad:
        return f"Unknown column {bad}. Numeric columns are: {', '.join(NUMERIC)}."
    return None


def currency_note(topic: str, cols: list[str]) -> str | None:
    if topic == "both" and "median_household_income" in cols:
        return ("median_household_income mixes CAD and USD; use median_household_income_usd "
                "to compare the two countries.")
    return None


# =========================================================================== TOOLS
@server.tool()
def list_topics(refresh: bool = False) -> str:
    """List the Kafka topics census.canada and census.usa: rows, offsets, source.
    Use it when asked which data or topics are available. refresh=true re-reads Kafka."""
    err = load_topics(refresh=bool(refresh))
    if err:
        return tool_error(err)
    topics = []
    for key in TOPICS:
        p = PROV[key]
        topics.append({"topic": p["topic"], "rows": p["rows"],
                       "columns": [c for c in DATA[key].columns if c not in ("schema_version", "source_file")],
                       "offsets": p["offsets"], "messages_read": p["messages_read"],
                       "duplicates_removed": p["duplicates_removed"],
                       "loaded_at": p["loaded_at"], "source": p["source"]})
    return ok({"topics": topics})


@server.tool()
def query_census(topic: str, metric: str, group_by: str = "region", agg: str = "mean",
                 region: str | None = None, min_population: int | None = None, top_n: int = 10) -> str:
    """Compare a metric: average, median, sum or count per region or country; top or which region.
    topic: canada, usa or both. metric: a numeric column. group_by: region, country or none.
    agg: mean, median, sum or count. Optional region, min_population, top_n (3-20).
    Charts: bar, box, histogram."""
    err = load_topics()
    if err:
        return tool_error(err)
    args = {"topic": topic, "metric": metric, "group_by": group_by, "agg": agg,
            "region": region, "min_population": min_population, "top_n": top_n}
    if (e := check_topic(topic)) or (e := check_columns([metric])):
        return tool_error(e)
    if group_by not in ("region", "country", "none"):
        return tool_error(f"Unknown group_by '{group_by}'. Use one of: region, country, none.")
    if agg not in ("mean", "median", "sum", "count"):
        return tool_error(f"Unknown agg '{agg}'. Use one of: mean, median, sum, count.")
    try:
        top_n = int(top_n)
    except (TypeError, ValueError):
        return tool_error("top_n must be a whole number between 3 and 20.")
    if not 3 <= top_n <= 20:
        return tool_error(f"top_n={top_n} is out of range. Use a value between 3 and 20.")

    df = frame_for(topic)
    if region:
        regions = sorted(df["region"].unique())
        match = [r for r in regions if r.lower() == str(region).lower()]
        if not match:
            return tool_error(f"Unknown region '{region}' in topic {topic}. Valid regions: {', '.join(regions)}.")
        df = df[df["region"] == match[0]]
    if min_population is not None:
        df = df[df["population"] >= float(min_population)]
    df = df.dropna(subset=[metric])
    if df.empty:
        return tool_error("No rows left after the filters. Lower min_population or remove the region filter.")

    if group_by == "none":
        g = df.groupby("country")[metric]           # one value per country (one row if one topic)
        table = g.agg(agg).rename("value").to_frame().join(g.size().rename("n")).reset_index()
        table["group"] = table["country"]
    else:
        keys = ["country"] if group_by == "country" else ["country", "region"]
        g = df.groupby(keys)[metric]
        table = g.agg(agg).rename("value").to_frame().join(g.size().rename("n")).reset_index()
        table["group"] = table[keys[-1]]
    table = table.sort_values("value", ascending=False).head(top_n)
    rows = [{"group": r.group, "country": r.country, "value": _r(r.value, 3), "n": int(r.n)}
            for r in table.itertuples()]

    dataset_id = make_id("q_", "query_census", args, topic)
    src = source_of(topic)
    shown = df[df["region"].isin(table["group"])] if group_by == "region" else df
    RESULTS[dataset_id] = {"kind": "query", "topic": topic, "metric": metric, "group_by": group_by,
                           "agg": agg, "table": table, "rows": shown.copy(), "source": src}
    result = {"dataset_id": dataset_id, "topic": topic, "metric": metric, "group_by": group_by,
              "agg": agg, "unit": UNITS[metric], "rows": rows, "n_rows_used": int(len(df)),
              "allowed_charts": ["bar", "box", "histogram"], "source": src}
    if note := currency_note(topic, [metric]):
        result["warning"] = note
    return ok(result)


@server.tool()
def run_linear_regression(topic: str, target: str, features: list[str], test_size: float = 0.2,
                          seed: int = 42, country_effect: bool = False) -> str:
    """Linear regression to predict or explain a target: relationship, depends on, effect of.
    topic: canada, usa or both. target: a numeric column. features: 1-4 numeric columns, not the target.
    Returns R² on train and test and RMSE. Charts: bar, box, histogram, scatter, heatmap, and
    regression (one feature only). Not for grouping: use run_kmeans."""
    err = load_topics()
    if err:
        return tool_error(err)
    features = as_list(features)
    args = {"topic": topic, "target": target, "features": features, "test_size": test_size,
            "seed": seed, "country_effect": bool(country_effect)}
    if (e := check_topic(topic)) or (e := check_columns([target] + features)):
        return tool_error(e)
    if not 1 <= len(features) <= 4:
        return tool_error(f"Give 1 to 4 features (you gave {len(features)}). Numeric columns: {', '.join(NUMERIC)}.")
    if target in features:
        return tool_error(f"The target '{target}' is also listed in features. Remove it from features.")
    if len(set(features)) != len(features):
        return tool_error("A feature is listed twice. Give each feature once.")
    try:
        test_size, seed = float(test_size), int(seed)
    except (TypeError, ValueError):
        return tool_error("test_size must be a number between 0.1 and 0.4 and seed a whole number.")
    if not 0.1 <= test_size <= 0.4:
        return tool_error(f"test_size={test_size} is out of range. Use a value between 0.1 and 0.4.")
    if country_effect and topic != "both":
        return tool_error("country_effect=true only makes sense with topic='both'.")

    df = frame_for(topic)
    before = len(df)
    df = df.dropna(subset=[target] + features).reset_index(drop=True)
    n_dropped = before - len(df)
    used = list(features)
    if country_effect:
        df["is_usa"] = (df["country"] == "USA").astype(float)
        used.append("is_usa")
    if len(df) < 10:
        return tool_error("Fewer than 10 rows left after dropping missing values.")

    X, y = df[used].to_numpy(float), df[target].to_numpy(float)
    idx = np.arange(len(df))
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, test_size=test_size, seed=seed)
    _, idx_te, _, _ = ml.train_test_split(idx, idx, test_size=test_size, seed=seed)  # same shuffle
    idx_te = idx_te.ravel().astype(int)
    b0, b = ml.fit_linear_regression(X_tr, y_tr)
    p_tr, p_te = ml.predict(X_tr, b0, b), ml.predict(X_te, b0, b)

    test_rows = df.iloc[idx_te].copy()
    test_rows["actual"] = y_te
    test_rows["predicted"] = p_te
    test_rows["residual"] = y_te - p_te

    dataset_id = make_id("lr_", "run_linear_regression", args, topic)
    allowed = ["bar", "box", "histogram", "scatter", "heatmap"]
    if len(used) == 1:
        allowed.insert(4, "regression")
    src = source_of(topic)
    coefs = {f: _r(c, 4) for f, c in zip(used, b)}
    eq = f"{target} = {b0:,.2f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):,.4f}·{f}" for f, c in zip(used, b))
    RESULTS[dataset_id] = {"kind": "linreg", "topic": topic, "target": target, "features": used,
                           "intercept": b0, "coefs": dict(zip(used, b)), "rows": df, "test": test_rows,
                           "allowed": allowed, "source": src, "equation": eq}
    result = {"dataset_id": dataset_id, "kind": "linreg", "topic": topic, "target": target,
              "features": used, "intercept": _r(b0, 4), "coefficients": coefs,
              "equation": eq,
              "r2_train": _r(ml.r2_score(y_tr, p_tr)), "r2_test": _r(ml.r2_score(y_te, p_te)),
              "rmse_test": _r(ml.rmse(y_te, p_te), 3),
              "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "n_dropped": int(n_dropped),
              "allowed_charts": allowed, "source": src}
    if note := currency_note(topic, [target] + features):
        result["warning"] = note
    return ok(result)


@server.tool()
def run_kmeans(topic: str, features: list[str], k: int | str = 3, seed: int = 42) -> str:
    """KMeans to group, cluster or segment similar areas into types of regions.
    topic: canada, usa or both. features: 2-4 numeric columns. k: 2-8 or "auto" (elbow).
    Returns cluster sizes and centroids. Charts: bar, box, histogram, scatter, heatmap.
    Not for predicting: use run_linear_regression."""
    err = load_topics()
    if err:
        return tool_error(err)
    features = as_list(features)
    if (e := check_topic(topic)) or (e := check_columns(features)):
        return tool_error(e)
    if not 2 <= len(features) <= 4:
        return tool_error(f"Give 2 to 4 features (you gave {len(features)}). Numeric columns: {', '.join(NUMERIC)}.")
    if len(set(features)) != len(features):
        return tool_error("A feature is listed twice. Give each feature once.")
    auto = isinstance(k, str) and k.strip().lower() == "auto"
    if not auto:
        try:
            k = int(k)
        except (TypeError, ValueError):
            return tool_error(f"k='{k}' is not valid. Use a whole number from 2 to 8, or \"auto\".")
        if not 2 <= k <= 8:
            return tool_error(f"k={k} is out of range. Use a whole number from 2 to 8, or \"auto\" for the elbow method.")
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        return tool_error("seed must be a whole number.")
    args = {"topic": topic, "features": features, "k": "auto" if auto else k, "seed": seed,
            "scaled": SCALE_FEATURES}

    df = frame_for(topic).dropna(subset=features).reset_index(drop=True)
    raw = df[features].to_numpy(float)
    if SCALE_FEATURES:
        Xs, means, stds = ml.zscore(raw)
    else:
        Xs, means, stds = raw, np.zeros(raw.shape[1]), np.ones(raw.shape[1])

    inertia_by_k = None
    if auto:
        inertia_by_k = ml.elbow(Xs, seed=seed)
        k = ml.pick_elbow(inertia_by_k)
    labels, cents, inertia = ml.kmeans(Xs, k, seed=seed)
    cents_orig = cents * stds + means
    zs, zm, zsd = ml.zscore(raw)                              # z-score centroids for the heatmap
    cents_z = (cents_orig - zm) / zsd

    df["cluster"] = labels
    sizes = {str(c): int((labels == c).sum()) for c in range(k)}
    centroids = [{"cluster": c, **{f: _r(v, 3) for f, v in zip(features, cents_orig[c])}} for c in range(k)]
    centroids_z = [{"cluster": c, **{f: _r(v, 3) for f, v in zip(features, cents_z[c])}} for c in range(k)]
    by_country = None
    if topic == "both":
        by_country = {str(c): df[df.cluster == c]["country"].value_counts().to_dict() for c in range(k)}

    dataset_id = make_id("km_", "run_kmeans", args, topic)
    allowed = ["bar", "box", "histogram", "scatter", "heatmap"]
    src = source_of(topic)
    RESULTS[dataset_id] = {"kind": "kmeans", "topic": topic, "features": features, "k": k, "auto": auto,
                           "rows": df, "centroids": pd.DataFrame(centroids),
                           "centroids_z": pd.DataFrame(centroids_z),
                           "inertia_by_k": inertia_by_k, "allowed": allowed, "source": src}
    result = {"dataset_id": dataset_id, "kind": "kmeans", "topic": topic, "k": k, "k_auto": auto,
              "features": features, "scaled": SCALE_FEATURES, "cluster_sizes": sizes,
              "centroids": centroids, "centroids_z": centroids_z, "inertia": _r(inertia, 3),
              "inertia_by_k": {str(kk): _r(v, 3) for kk, v in inertia_by_k.items()} if inertia_by_k else None,
              "n_rows": int(len(df)), "allowed_charts": allowed, "source": src}
    if by_country:
        result["clusters_by_country"] = by_country
    if note := currency_note(topic, features):
        result["warning"] = note
    return ok(result)


# --------------------------------------------------------------------------- charts
def _finish(fig, ax, title, src, dataset_id, chart_type, data: pd.DataFrame) -> dict:
    ax.set_title(textwrap.fill(title, 70), fontsize=12, weight="bold")
    fig.text(0.01, 0.005, source_line(src), fontsize=7.5, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(CONFIG["charts_dir"])
    out.mkdir(parents=True, exist_ok=True)
    stem = _safe_filename(f"{dataset_id}_{chart_type}")
    png, csv = out / f"{stem}.png", out / f"{stem}.csv"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    data.to_csv(csv, index=False)
    return {"chart_path": str(png), "data_path": str(csv), "chart_type": chart_type,
            "dataset_id": dataset_id, "n_points": int(len(data))}


def _hue(res, hue, default):
    if hue:
        return hue
    return "country" if res["topic"] == "both" and default is None else default


def _pick(col, default, valid, what):
    col = col or default
    if col not in valid:
        raise ValueError(f"Unknown {what} '{col}'. Use one of: {', '.join(valid)}.")
    return col


def _chart_query(res, chart_type, x, y, hue, title):
    metric, agg = res["metric"], res["agg"]
    if chart_type == "bar":
        data = res["table"][["group", "country", "value", "n"]].copy()
        fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(data) + 1.5)))
        sns.barplot(data=data, y="group", x="value", hue="country" if res["topic"] == "both" else None,
                    dodge=False, ax=ax, orient="h")
        if res["topic"] == "both":
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1), title="country")
        ax.set_xlabel(f"{agg} of {unit_label(metric)}")
        ax.set_ylabel(res["group_by"] if res["group_by"] != "none" else "country")
        t = title or f"{agg.capitalize()} {metric} by {res['group_by']} (largest first)"
        return fig, ax, t, data
    rows = res["rows"]
    if chart_type == "box":
        xcol = x or ("region" if res["group_by"] == "region" else "country")
        data = rows[["country", "region", "area_code", metric]].copy()
        order = (data.groupby(xcol)[metric].median().sort_values(ascending=False).index)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        hue_col = "country" if res["topic"] == "both" or xcol == "country" else None
        sns.boxplot(data=data, x=xcol, y=metric, order=order, hue=hue_col, dodge=False, ax=ax,
                    legend=xcol != "country" and hue_col is not None)
        ax.set_xlabel(xcol)
        ax.set_ylabel(unit_label(metric))
        ax.tick_params(axis="x", rotation=45)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        return fig, ax, title or f"Spread of {metric} per {xcol}", data
    if chart_type == "histogram":
        data = rows[["country", "region", "area_code", metric]].copy()
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(data=data, x=metric, hue=hue or "country", kde=True, ax=ax,
                     stat="density" if res["topic"] == "both" else "count", common_norm=False)
        ax.set_xlabel(unit_label(metric))
        ax.set_ylabel("density" if res["topic"] == "both" else "number of areas")
        return fig, ax, title or f"Distribution of {metric}", data
    raise ValueError("refused")


def _chart_linreg(res, chart_type, x, y, hue, title):
    target, feats, test = res["target"], res["features"], res["test"]
    hue_col = hue or ("country" if res["topic"] == "both" else None)
    if chart_type == "bar":
        data = pd.DataFrame({"feature": list(res["coefs"]), "coefficient": list(res["coefs"].values())})
        data = data.sort_values("coefficient", key=abs, ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4 + 0.3 * len(data)))
        sns.barplot(data=data, x="coefficient", y="feature", ax=ax, orient="h")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"coefficient ({UNITS.get(target, '')} per unit of the feature)")
        ax.set_ylabel("feature")
        return fig, ax, title or f"Linear regression coefficients for {target}", data
    if chart_type == "box":
        data = test[["country", "region", "area_code", "actual", "predicted", "residual"]].copy()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(data=data, x="country", y="residual", hue="country", ax=ax)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("country")
        ax.set_ylabel(f"test residual, actual − predicted ({UNITS[target]})")
        return fig, ax, title or f"Test residuals of {target} per country", data
    if chart_type == "histogram":
        data = test[["country", "region", "area_code", "actual", "predicted", "residual"]].copy()
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(data=data, x="residual", hue="country", kde=True, ax=ax)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"test residual, actual − predicted ({UNITS[target]})")
        ax.set_ylabel("number of areas")
        return fig, ax, title or f"Distribution of the test residuals ({target})", data
    if chart_type == "scatter":
        data = test[["country", "region", "area_code", "actual", "predicted", "residual"]].copy()
        fig, ax = plt.subplots(figsize=(7, 6.5))
        sns.scatterplot(data=data, x="actual", y="predicted", hue=hue_col, ax=ax, alpha=0.8)
        lo, hi = min(data.actual.min(), data.predicted.min()), max(data.actual.max(), data.predicted.max())
        ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1, label="y = x (perfect prediction)")
        ax.legend()
        ax.set_xlabel(f"actual {unit_label(target)}")
        ax.set_ylabel(f"predicted {unit_label(target)}")
        return fig, ax, title or f"Actual vs predicted {target} (test set)", data
    if chart_type == "regression":
        f = feats[0]
        rows = res["rows"]
        data = rows[["country", "region", "area_code", f, target]].copy()
        fig, ax = plt.subplots(figsize=(8, 6))
        palette = sns.color_palette()
        for i, (country, part) in enumerate(data.groupby("country")):
            sns.regplot(data=part, x=f, y=target, ax=ax, color=palette[i],
                        scatter_kws={"alpha": 0.5, "s": 18}, label=country)
        xs = np.linspace(data[f].min(), data[f].max(), 50)
        ax.plot(xs, res["intercept"] + res["coefs"][f] * xs, color="black", lw=1.5,
                label=f"our fit: {res['intercept']:,.0f} + {res['coefs'][f]:,.1f}·x")
        ax.legend()
        ax.set_xlabel(unit_label(f))
        ax.set_ylabel(unit_label(target))
        return fig, ax, title or f"{target} vs {f}", data
    if chart_type == "heatmap":
        cols = [target] + [c for c in feats if c != "is_usa"]
        data = res["rows"][cols].corr()
        fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 3, 1.2 * len(cols) + 2.5))
        sns.heatmap(data, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
        ax.set_xlabel("column")
        ax.set_ylabel("column")
        return fig, ax, title or "Correlation matrix (Pearson r, no unit)", data.reset_index(names="column")
    raise ValueError("refused")


def _chart_kmeans(res, chart_type, x, y, hue, title):
    feats, rows = res["features"], res["rows"]
    rows = rows.assign(cluster=rows["cluster"].astype(str))
    base = ["country", "region", "area_code", "cluster"]
    if chart_type == "bar":
        if res["auto"]:
            ibk = res["inertia_by_k"]
            data = pd.DataFrame({"k": list(ibk), "inertia": list(ibk.values())})
            data["chosen"] = data["k"] == res["k"]
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=data, x="k", y="inertia", hue="chosen", dodge=False, ax=ax,
                        palette={True: "#d62728", False: "#7f9fbf"})
            ax.set_xlabel("number of clusters k")
            ax.set_ylabel("inertia (sum of squared z-score distances)")
            return fig, ax, title or f"Elbow: inertia per k (chosen k = {res['k']})", data
        data = rows.groupby("cluster").size().rename("areas").reset_index()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=data, x="cluster", y="areas", hue="cluster", ax=ax, legend=False)
        ax.set_xlabel("cluster")
        ax.set_ylabel("number of areas")
        return fig, ax, title or f"Cluster sizes (k = {res['k']})", data
    if chart_type in ("box", "histogram"):
        f = _pick(y or x, feats[0], feats, "feature")
        data = rows[base + [f]].copy()
        fig, ax = plt.subplots(figsize=(8, 5))
        if chart_type == "box":
            order = sorted(data["cluster"].unique(), key=int)
            sns.boxplot(data=data, x="cluster", y=f, hue="cluster", order=order, hue_order=order,
                        ax=ax, legend=False)
            ax.set_xlabel("cluster")
            ax.set_ylabel(unit_label(f))
            return fig, ax, title or f"Spread of {f} per cluster", data
        sns.histplot(data=data, x=f, hue="cluster", hue_order=sorted(data["cluster"].unique(), key=int),
                     kde=True, ax=ax)
        ax.set_xlabel(unit_label(f))
        ax.set_ylabel("number of areas")
        return fig, ax, title or f"Distribution of {f} by cluster", data
    if chart_type == "scatter":
        fx = _pick(x, feats[0], feats, "feature")
        fy = _pick(y, feats[1] if feats[1] != fx else feats[0], feats, "feature")
        data = rows[base + list(dict.fromkeys([fx, fy]))].copy()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=data, x=fx, y=fy, hue="cluster", hue_order=sorted(data["cluster"].unique(), key=int),
                        style="country" if res["topic"] == "both" else None, ax=ax, alpha=0.75, s=28)
        c = res["centroids"]
        ax.scatter(c[fx], c[fy], marker="X", s=220, c="black", edgecolor="white", linewidth=1.5,
                   label="centroid", zorder=5)
        ax.legend(fontsize=8)
        ax.set_xlabel(unit_label(fx))
        ax.set_ylabel(unit_label(fy))
        return fig, ax, title or f"KMeans clusters (k = {res['k']}): {fx} vs {fy}", data
    if chart_type == "heatmap":
        data = res["centroids_z"].set_index("cluster")[feats]
        fig, ax = plt.subplots(figsize=(1.8 * len(feats) + 3, 0.7 * len(data) + 2.5))
        sns.heatmap(data, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
        ax.set_xlabel("feature (z-score, standard deviations from the mean)")
        ax.set_ylabel("cluster")
        return fig, ax, title or "Cluster centroids in z-scores", data.reset_index()
    raise ValueError("refused")


@server.tool()
def plot_chart(dataset_id: str, chart_type: str, x: str | None = None, y: str | None = None,
               hue: str | None = None, title: str | None = None) -> str:
    """Draw a seaborn chart of a result. dataset_id: from query_census, run_linear_regression or
    run_kmeans. chart_type: bar, box, histogram, scatter, regression or heatmap (one of allowed_charts).
    Optional x, y, hue, title. A follow-up "now as a box plot" reuses the same dataset_id."""
    if dataset_id not in RESULTS:
        known = ", ".join(list(RESULTS)[-8:]) or "none yet"
        return tool_error(f"Unknown dataset_id '{dataset_id}'. Run query_census, run_linear_regression or "
                          f"run_kmeans first. Known ids: {known}.")
    if chart_type not in CHART_TYPES:
        return tool_error(f"Unknown chart_type '{chart_type}'. Use one of: {', '.join(CHART_TYPES)}.")
    res = RESULTS[dataset_id]
    allowed = {"query": ["bar", "box", "histogram"]}.get(res["kind"]) or res["allowed"]
    if chart_type not in allowed:
        why = {
            ("query", "scatter"): "a query result has one metric only, a scatter needs two numeric axes",
            ("query", "regression"): "a query result has no fitted model",
            ("query", "heatmap"): "a query result has one metric only, a heatmap needs several",
            ("linreg", "regression"): "the regression chart needs exactly one feature",
            ("kmeans", "regression"): "KMeans has no fitted line; use scatter to see the clusters",
        }.get((res["kind"], chart_type), "it does not fit this result")
        return tool_error(f"chart_type '{chart_type}' is refused for this {res['kind']} result: {why}. "
                          f"allowed_charts: {', '.join(allowed)}.")
    try:
        drawer = {"query": _chart_query, "linreg": _chart_linreg, "kmeans": _chart_kmeans}[res["kind"]]
        fig, ax, t, data = drawer(res, chart_type, x, y, hue, title)
        out = _finish(fig, ax, t, res["source"], dataset_id, chart_type, data)
    except ValueError as exc:
        plt.close("all")
        return tool_error(str(exc))
    except Exception as exc:                                             # noqa: BLE001
        plt.close("all")
        log.exception("plot failed")
        return tool_error(f"Could not draw the chart: {type(exc).__name__}: {exc}")
    log.info("chart %s", out["chart_path"])
    return ok(out)


# --------------------------------------------------------------------------- resource + prompt
@server.resource("census://schema", name="census_schema", mime_type="text/markdown",
                 description="Meaning, unit and measurement differences of every census column")
def census_schema() -> str:
    try:
        return Path(CONFIG["knowledge"]).read_text(encoding="utf-8")
    except OSError as exc:
        return f"census_schema.md not found: {exc}"


@server.prompt()
def compare_countries(metric: str) -> str:
    """Compare one metric between Canada and the USA."""
    return (f"Compare {metric} between Canada and the USA. Call query_census(topic='both', "
            f"metric='{metric}', group_by='country', agg='median'), then plot_chart with chart_type='box'. "
            f"Mention any measurement difference between the two censuses from census://schema.")


# --------------------------------------------------------------------------- main
def configure(argv=None):
    ap = argparse.ArgumentParser(description="census-analytics MCP server")
    ap.add_argument("--bootstrap-servers", default="localhost:9092")
    ap.add_argument("--offline-dir", default=None, help="read the CSVs instead of Kafka (tests only)")
    ap.add_argument("--charts-dir", default="charts")
    ap.add_argument("--knowledge", default="census_schema.md", help="served as census://schema")
    args, _ = ap.parse_known_args(argv)     # parse_known_args: ignore Jupyter's own flags
    CONFIG.update({"bootstrap": args.bootstrap_servers, "offline_dir": args.offline_dir,
                   "charts_dir": Path(args.charts_dir), "knowledge": Path(args.knowledge)})
    return args


def main():
    configure()
    t0 = time.time()
    err = load_topics()
    if err:
        log.error("%s (the tools will retry on each call)", err)
    else:
        log.info("both topics loaded in %.1f s", time.time() - t0)
    server.run()      # stdio transport; nothing else may write to stdout


if __name__ == "__main__":
    main()
