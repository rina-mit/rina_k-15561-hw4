"""Feature engineering for NYC departure-delay prediction (nycflights23).

Prediction setting: an airline operations-control analyst scores each flight
2 hours before its scheduled departure (T-2h). Every feature must be knowable
at that moment. Two feature sets are produced:

* BOOKING features  - known when the schedule is published (carrier, route,
  time of day, aircraft, calendar). Used for the "booking-time" variant.
* OPS features      - BOOKING + weather observed at T-2h + how delayed the
  origin airport has been in the 3 hours before T-2h.

Columns that describe what actually happened to the flight itself
(dep_time, arr_time, arr_delay, air_time) are never used as inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DELAY_MIN = 15          # US DOT definition of a delayed departure
LEAD_MIN = 120          # prediction is made 2 hours before scheduled departure
WINDOW_MIN = 180        # look-back window for airport congestion features

CAT_COLS = ["carrier", "origin", "dest"]
BOOKING_NUM = [
    "month", "dow", "sched_hour", "distance", "plane_age", "seats",
    "days_to_holiday", "sched_flights_origin_hour",
]
WEATHER_NUM = [
    "wx_temp", "wx_dewp", "wx_humid", "wx_wind_speed", "wx_wind_gust",
    "wx_precip", "wx_precip_3h", "wx_pressure", "wx_visib",
]
CONGESTION_NUM = ["cong_n_departed", "cong_mean_delay", "cong_share_delayed"]
BOOKING_FEATURES = CAT_COLS + BOOKING_NUM
OPS_FEATURES = BOOKING_FEATURES + WEATHER_NUM + CONGESTION_NUM

US_HOLIDAYS_2023 = pd.to_datetime([
    "2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29",
    "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10",
    "2023-11-23", "2023-12-25", "2024-01-01",
])


def _read(name: str) -> pd.DataFrame:
    path = RAW / f"{name}.rda"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `bash scripts/download_data.sh` first.")
    return next(iter(pyreadr.read_r(str(path)).values()))


def _hhmm_to_minutes(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    return (x // 100) * 60 + (x % 100)


def load_flights() -> pd.DataFrame:
    f = _read("flights")
    planes = _read("planes")[["tailnum", "year", "seats"]].rename(
        columns={"year": "plane_year"})
    f = f.merge(planes, on="tailnum", how="left")

    date = pd.to_datetime(dict(year=f.year, month=f.month, day=f.day))
    f["sched_dt"] = date + pd.to_timedelta(
        _hhmm_to_minutes(f.sched_dep_time), unit="min")
    # actual departure = schedule + delay (robust to flights departing after midnight)
    f["actual_dt"] = f.sched_dt + pd.to_timedelta(f.dep_delay, unit="min")
    f["cancelled"] = f.dep_delay.isna()
    f["delayed"] = (f.dep_delay >= DELAY_MIN).astype("float")
    f.loc[f.cancelled, "delayed"] = np.nan

    f["dow"] = f.sched_dt.dt.dayofweek
    f["sched_hour"] = f.sched_dt.dt.hour
    f["plane_age"] = 2023 - pd.to_numeric(f.plane_year, errors="coerce")
    f["seats"] = pd.to_numeric(f.seats, errors="coerce")
    d = f.sched_dt.dt.normalize().values[:, None] - US_HOLIDAYS_2023.values[None, :]
    f["days_to_holiday"] = np.abs(d.astype("timedelta64[D]").astype(int)).min(axis=1)
    f["sched_flights_origin_hour"] = f.groupby(
        ["origin", f.sched_dt.dt.floor("h")]).flight.transform("size")
    return f


def add_weather(f: pd.DataFrame) -> pd.DataFrame:
    """Weather observed at the origin roughly 3 hours before departure
    (the hourly report one hour before T-2h, to be safe about report timing)."""
    w = _read("weather").copy()
    w["time_hour"] = pd.to_datetime(w.time_hour)
    w = w.sort_values(["origin", "time_hour"])
    w["precip_3h"] = w.groupby("origin").precip.transform(
        lambda s: s.rolling(3, min_periods=1).sum())
    keep = ["temp", "dewp", "humid", "wind_speed", "wind_gust", "precip",
            "precip_3h", "pressure", "visib"]
    w = w[["origin", "time_hour"] + keep].rename(
        columns={c: f"wx_{c}" for c in keep})
    w = w.drop_duplicates(["origin", "time_hour"])
    f = f.copy()
    # one extra hour of margin: an hourly report stamped HH may be issued late in the hour
    f["wx_hour"] = (f.sched_dt - pd.Timedelta(minutes=LEAD_MIN)).dt.floor("h") - pd.Timedelta(hours=1)
    f = f.merge(w.rename(columns={"time_hour": "wx_hour"}),
                on=["origin", "wx_hour"], how="left")
    return f


def add_congestion(f: pd.DataFrame) -> pd.DataFrame:
    """Delay of flights that already left the same airport in the 3 hours
    before T-2h. Only flights whose *actual* departure is <= T-2h are counted,
    so nothing from the future leaks in."""
    f = f.copy()
    cutoff = (f.sched_dt - pd.Timedelta(minutes=LEAD_MIN)).values
    start = cutoff - np.timedelta64(WINDOW_MIN, "m")
    n = np.zeros(len(f)); mean = np.full(len(f), np.nan); share = np.full(len(f), np.nan)
    for org, idx in f.groupby("origin").indices.items():
        dep = f.iloc[idx]
        dep = dep[~dep.cancelled].sort_values("actual_dt")
        t = dep.actual_dt.values
        c_delay = np.concatenate([[0.0], np.cumsum(dep.dep_delay.values)])
        c_late = np.concatenate([[0.0], np.cumsum(dep.dep_delay.values >= DELAY_MIN)])
        hi = np.searchsorted(t, cutoff[idx], side="right")
        lo = np.searchsorted(t, start[idx], side="right")
        cnt = hi - lo
        n[idx] = cnt
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[idx] = np.where(cnt > 0, (c_delay[hi] - c_delay[lo]) / cnt, np.nan)
            share[idx] = np.where(cnt > 0, (c_late[hi] - c_late[lo]) / cnt, np.nan)
    f["cong_n_departed"] = n
    f["cong_mean_delay"] = mean
    f["cong_share_delayed"] = share
    return f


def build_dataset() -> pd.DataFrame:
    f = add_congestion(add_weather(load_flights()))
    for c in CAT_COLS:
        f[c] = f[c].astype("category")
    split = np.select([f.month <= 9, f.month == 10], ["train", "val"], "test")
    f["split"] = split
    return f


if __name__ == "__main__":
    df = build_dataset()
    out = Path(__file__).resolve().parents[1] / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "flights_features.parquet", index=False)
    print(df.shape)
    print(df.groupby("split").agg(n=("delayed", "size"),
                                  cancelled=("cancelled", "sum"),
                                  delay_rate=("delayed", "mean")))
    print(df[OPS_FEATURES].isna().mean().round(3))
