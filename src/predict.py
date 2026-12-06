"""Score flights with the trained T-2h model.

Usage:
    python src/predict.py examples/sample_flights.csv            # writes predictions to stdout
    python src/predict.py examples/sample_flights.csv -o out.csv

Input: a CSV with one row per flight and the columns in OPS_FEATURES
(see README). Unexpected input is handled explicitly:
  * missing required columns          -> clear error, exit code 2
  * unknown carrier / origin / dest    -> scored (LightGBM treats as unseen) + warning column
  * non-numeric or out-of-range values -> set to missing, scored, warning column
  * optional features left blank       -> allowed (model handles missing values)
  * origin outside JFK/LGA/EWR         -> row rejected (model was never trained there)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ops_lgbm.joblib"
REQUIRED = ["carrier", "origin", "dest", "month", "dow", "sched_hour", "distance"]
VALID_ORIGINS = {"JFK", "LGA", "EWR"}
RANGES = {  # plausible ranges; values outside become missing
    "month": (1, 12), "dow": (0, 6), "sched_hour": (0, 23), "distance": (1, 10_000),
    "plane_age": (0, 60), "seats": (1, 900), "days_to_holiday": (0, 366),
    "sched_flights_origin_hour": (0, 500),
    "wx_temp": (-40, 120), "wx_dewp": (-60, 100), "wx_humid": (0, 100),
    "wx_wind_speed": (0, 150), "wx_wind_gust": (0, 200), "wx_precip": (0, 10),
    "wx_precip_3h": (0, 20), "wx_pressure": (900, 1100), "wx_visib": (0, 10),
    "cong_n_departed": (0, 1000), "cong_mean_delay": (-120, 1500),
    "cong_share_delayed": (0, 1),
}


class InputError(ValueError):
    pass


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python src/train_eval.py` first.")
    return joblib.load(path)


def prepare(df: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Validate and coerce raw input. Returns (X, warnings, ok_mask)."""
    if df.empty:
        raise InputError("Input has no rows.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InputError(f"Missing required column(s): {', '.join(missing)}")
    feats, cats = bundle["features"], bundle["categories"]
    df = df.copy()
    warn = pd.Series([""] * len(df), index=df.index, dtype=object)

    def add(mask, msg):
        warn[mask] = warn[mask] + msg + "; "

    for c in feats:                       # optional features may be absent entirely
        if c not in df.columns:
            df[c] = np.nan
    for c, levels in cats.items():
        s = df[c].astype("string").str.strip().str.upper()
        add(s.isna() | ~s.isin(levels), f"unknown {c}")
        df[c] = pd.Categorical(s.where(s.isin(levels)), categories=levels)
    for c in feats:
        if c in cats:
            continue
        raw = df[c]
        num = pd.to_numeric(raw, errors="coerce")
        add(raw.notna() & num.isna(), f"{c} not numeric")
        lo, hi = RANGES.get(c, (-np.inf, np.inf))
        bad = num.notna() & ((num < lo) | (num > hi))
        add(bad, f"{c} out of range")
        df[c] = num.mask(bad).astype(float)
    # rows whose required numeric fields are unusable, or origin not in NYC, are rejected
    origin_raw = df["origin"].astype("string")
    ok = origin_raw.isin(list(VALID_ORIGINS)).fillna(False)
    for c in ("month", "dow", "sched_hour", "distance"):
        ok &= df[c].notna()
    add(~ok, "REJECTED (needs NYC origin and valid month/dow/sched_hour/distance)")
    return df[feats], warn.str.rstrip("; "), ok


def predict(df: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    bundle = bundle or load_model()
    X, warn, ok = prepare(df, bundle)
    p = pd.Series(np.nan, index=df.index)
    if ok.any():
        p[ok] = bundle["model"].predict_proba(X[ok])[:, 1]
    out = df.copy()
    out["p_delay"] = p.round(4)
    out["alert"] = np.where(ok, p >= bundle["threshold"], pd.NA)
    out["warnings"] = warn
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    try:
        df = pd.read_csv(a.csv)
        res = predict(df)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    except (InputError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"error: invalid input: {e}", file=sys.stderr); return 2
    if a.out:
        res.to_csv(a.out, index=False); print(f"wrote {len(res)} rows to {a.out}")
    else:
        res.to_csv(sys.stdout, index=False)
    n_rej = res.p_delay.isna().sum()
    if n_rej:
        print(f"warning: {n_rej} row(s) rejected - see 'warnings' column", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
