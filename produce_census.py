"""produce_census.py - one CSV row = one Kafka message (key = area_code).

Usage:
    python produce_census.py --file data/canada_census_2021.csv --topic census.canada
    python produce_census.py --file data/usa_census_2021.csv    --topic census.usa
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer


def clean(value):
    """NaN -> None (JSON null); numpy scalars -> plain Python."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):  # numpy int64 / float64
        value = value.item()
        if isinstance(value, float) and math.isnan(value):
            return None
    return value


def main():
    ap = argparse.ArgumentParser(description="Publish a census CSV to a Kafka topic")
    ap.add_argument("--file", required=True, help="CSV file, e.g. data/canada_census_2021.csv")
    ap.add_argument("--topic", required=True, help="topic, e.g. census.canada")
    ap.add_argument("--bootstrap-servers", default="localhost:9092")
    args = ap.parse_args()

    source_file = Path(args.file).name
    table = pd.read_csv(args.file, dtype={"area_code": str})   # keep leading zeros

    stats = {"ok": 0, "failed": 0, "offsets": []}

    def on_delivery(err, msg):
        if err is not None:
            stats["failed"] += 1
            print(f"delivery failed for key {msg.key()}: {err}", file=sys.stderr)
        else:
            stats["ok"] += 1
            stats["offsets"].append(msg.offset())

    producer = Producer({"bootstrap.servers": args.bootstrap_servers,
                         "enable.idempotence": True,      # no duplicates from retries
                         "linger.ms": 20})

    for row in table.to_dict(orient="records"):
        row = {k: clean(v) for k, v in row.items()}
        value = {"schema_version": 1, "source_file": source_file, **row}
        producer.produce(args.topic,
                         key=str(row["area_code"]).encode("utf-8"),
                         value=json.dumps(value).encode("utf-8"),
                         on_delivery=on_delivery)
        producer.poll(0)   # serve delivery callbacks while producing

    remaining = producer.flush(30)
    if remaining:
        print(f"WARNING: {remaining} messages still in the queue after 30 s", file=sys.stderr)

    if stats["offsets"]:
        print(f"{args.topic}: sent {stats['ok']} messages from {source_file} "
              f"(failed {stats['failed']}), offsets {min(stats['offsets'])}-{max(stats['offsets'])}")
    else:
        print(f"{args.topic}: nothing delivered (failed {stats['failed']}). Is Kafka running?")
        sys.exit(1)


if __name__ == "__main__":
    main()
