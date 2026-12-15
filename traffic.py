"""Data contract, chronological splits, and departure decision logic."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/492/metro%2Binterstate%2Btraffic%2Bvolume.zip"
CSV_NAME = "Metro_Interstate_Traffic_Volume.csv.gz"
TRAIN_END = "2017-01-01"
VAL_END = "2018-01-01"


def load_traffic(path: Path | None = None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path, usecols=["date_time", "traffic_volume"])
    with urlopen(DATA_URL, timeout=30) as response, ZipFile(BytesIO(response.read())) as archive:
        name, = (name for name in archive.namelist() if Path(name).name == CSV_NAME)
        with archive.open(name) as compressed:
            return pd.read_csv(compressed, compression="gzip", usecols=["date_time", "traffic_volume"])


def one_row_per_hour(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = raw[["date_time", "traffic_volume"]].copy()
    rows["date_time"] = pd.to_datetime(rows["date_time"], errors="raise")
    rows["traffic_volume"] = pd.to_numeric(rows["traffic_volume"], errors="raise")
    if (rows.empty or rows["date_time"].isna().any()
            or not rows["date_time"].eq(rows["date_time"].dt.floor("h")).all()
            or not np.isfinite(rows["traffic_volume"]).all()
            or rows["traffic_volume"].lt(0).any()):
        raise ValueError("Expected local hourly timestamps and finite, nonnegative vehicle counts.")
    groups = rows.groupby("date_time", sort=True)["traffic_volume"]
    hourly = groups.median().rename("traffic_volume").reset_index()
    audit = {
        "raw_rows": len(rows),
        "unique_hours": len(hourly),
        "duplicate_rows_removed": len(rows) - len(hourly),
        "conflicting_hours_aggregated_by_median": int((groups.nunique() > 1).sum()),
    }
    return hourly, audit


def chronological_split(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = hourly["date_time"]
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ValueError("Sort and deduplicate before splitting.")
    splits = (hourly[ts < TRAIN_END], hourly[(ts >= TRAIN_END) & (ts < VAL_END)], hourly[ts >= VAL_END])
    if any(frame.empty for frame in splits):
        raise ValueError("Expected nonempty training, validation, and test periods.")
    return tuple(frame.copy() for frame in splits)


def calendar_features(date_time: pd.Series) -> np.ndarray:
    """Use only calendar facts available before the predicted hour."""
    ts = pd.to_datetime(date_time)
    hour = ts.dt.hour.to_numpy()
    day = ts.dt.dayofweek.to_numpy()
    month = ts.dt.month.to_numpy() - 1
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
        np.eye(7)[day],
    ]).astype("float32")


class CalendarAverage:
    """Mean for a matching weekday and hour, fitted on training rows only."""

    def __init__(self, train: pd.DataFrame):
        ts = train["date_time"]
        self.hourly = train.groupby([ts.dt.dayofweek, ts.dt.hour])["traffic_volume"].mean()
        self.overall = float(train["traffic_volume"].mean())

    def predict(self, date_time: pd.Series) -> np.ndarray:
        ts = pd.to_datetime(date_time)
        key = pd.MultiIndex.from_arrays([ts.dt.dayofweek, ts.dt.hour])
        return self.hourly.reindex(key).fillna(self.overall).to_numpy()


def error_metrics(actual, predicted) -> dict:
    errors = np.asarray(predicted) - np.asarray(actual)
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean()))}


def departure_decision(hourly: pd.DataFrame, min_difference: float) -> dict:
    """Select by forecast, never by observed volume; flag small differences."""
    if (len(hourly) < 2 or min_difference < 0 or not np.isfinite(min_difference)
            or hourly["date_time"].duplicated().any()
            or not np.isfinite(hourly["forecast"]).all()):
        raise ValueError("Expected at least two distinct hours and valid forecast values.")
    sorted_hours = hourly.sort_values(["forecast", "date_time"])
    best, runner_up = sorted_hours.iloc[:2].to_dict("records")
    difference = float(runner_up["forecast"] - best["forecast"])
    return {
        "hour": pd.Timestamp(best["date_time"]).strftime("%H:%M"),
        "volume": int(round(best["forecast"])),
        "difference": int(round(difference)),
        "too_close": difference <= min_difference,
    }
