"""Forecast reported northbound toll trips from I-87 Exit 18 to Exit 19."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from train import run_experiment

SOURCE = "https://data.ny.gov/resource/chzq-388p.json"
SOURCE_PAGE = "https://data.ny.gov/d/chzq-388p"
QUERY = {
    "$select": "date, beginning_time, sum(vehicle_count) as trips",
    "$where": "entrance='18' AND exit='19'",
    "$group": "date,beginning_time",
    "$order": "date,beginning_time",
    "$limit": 10000,
}


def prepare_trips(records: list[dict]) -> tuple[pd.DataFrame, dict]:
    frame = pd.DataFrame(records)
    if frame.empty or not {"date", "beginning_time", "trips"}.issubset(frame.columns):
        raise ValueError("No valid hourly toll-trip rows received.")
    date = pd.to_datetime(frame["date"], errors="raise")
    hour = pd.to_numeric(frame["beginning_time"], errors="raise")
    trips = pd.to_numeric(frame["trips"], errors="raise")
    if (date.isna().any() or not date.dt.year.eq(2019).all()
            or not date.eq(date.dt.normalize()).all()
            or not hour.between(0, 23).all() or not hour.mod(1).eq(0).all()
            or trips.isna().any() or trips.lt(0).any() or not trips.mod(1).eq(0).all()):
        raise ValueError("Expected a 2019 calendar date, a whole hour, and a nonnegative integer trip count.")
    rows = pd.DataFrame({
        "date_time": date + pd.to_timedelta(hour, unit="h"),
        "traffic_volume": trips,
    }).sort_values("date_time", ignore_index=True)
    if rows["date_time"].duplicated().any():
        raise ValueError("Expected the source query to return one row per reported hour.")
    counts = rows.groupby(rows["date_time"].dt.normalize()).size()
    return rows, {
        "origin_exit": "18", "destination_exit": "19",
        "observed_hours": len(rows), "complete_days": int((counts == 24).sum()),
        "missing_hours_not_imputed": 365 * 24 - len(rows),
        "observed_trips": int(rows["traffic_volume"].sum()),
        "source": SOURCE_PAGE,
    }


def split_i87(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = rows["date_time"]
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ValueError("Sort and validate the reported hours before splitting.")
    train_end, validation_end = "2019-09-01", "2019-11-01"
    train = rows[ts < train_end]
    validation = rows[(ts >= train_end) & (ts < validation_end)]
    test = rows[ts >= validation_end]
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("Expected nonempty January–August, September–October, and November–December periods.")
    return train.copy(), validation.copy(), test.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Optional JSON already grouped into date, beginning_time, and trips")
    parser.add_argument("--out", type=Path, default=Path("artifacts/i87"))
    args = parser.parse_args()
    if args.data:
        records = json.loads(args.data.read_text(encoding="utf-8"))
    else:
        with urlopen(f"{SOURCE}?{urlencode(QUERY)}", timeout=30) as response:
            records = json.load(response)
        if len(records) >= QUERY["$limit"]:
            raise ValueError("Source hit the row limit; refusing to train on a truncated result.")
    rows, audit = prepare_trips(records)
    print(json.dumps(run_experiment(split_i87(rows), audit, args.out), indent=2))
