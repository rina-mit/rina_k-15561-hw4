"""Tests: input handling of the predictor and leakage guards in the features.
Run with:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import OPS_FEATURES, BOOKING_FEATURES, LEAD_MIN, build_dataset  # noqa: E402
from predict import InputError, load_model, predict, main  # noqa: E402

GOOD = dict(carrier="B6", origin="JFK", dest="BOS", month=11, dow=4, sched_hour=17,
            distance=187, plane_age=10, seats=150, days_to_holiday=3,
            sched_flights_origin_hour=40, wx_temp=45, wx_dewp=30, wx_humid=55,
            wx_wind_speed=10, wx_wind_gust=12, wx_precip=0, wx_precip_3h=0,
            wx_pressure=1015, wx_visib=10, cong_n_departed=60,
            cong_mean_delay=25, cong_share_delayed=0.35)


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.fixture(scope="module")
def data():
    return build_dataset()


# ---------- leakage guards
def test_no_outcome_columns_in_features():
    leaky = {"dep_time", "dep_delay", "arr_time", "arr_delay", "air_time", "actual_dt", "delayed"}
    assert not leaky & set(OPS_FEATURES)
    assert set(BOOKING_FEATURES) <= set(OPS_FEATURES)


def test_congestion_only_uses_flights_departed_before_cutoff(data):
    d = data[data.cong_n_departed > 0].sample(25, random_state=0)
    for _, x in d.iterrows():
        cut = x.sched_dt - pd.Timedelta(minutes=LEAD_MIN)
        w = data[(data.origin == x.origin) & ~data.cancelled & (data.actual_dt <= cut)
                 & (data.actual_dt > cut - pd.Timedelta(hours=3))]
        assert len(w) == x.cong_n_departed
        assert np.isclose(w.dep_delay.mean(), x.cong_mean_delay)


def test_weather_is_observed_before_cutoff(data):
    lag = (data.sched_dt - data.wx_hour) / pd.Timedelta(minutes=1)
    assert (lag >= LEAD_MIN + 60).all()


def test_split_is_chronological(data):
    assert data[data.split == "train"].sched_dt.max() < data[data.split == "val"].sched_dt.min()
    assert data[data.split == "val"].sched_dt.max() < data[data.split == "test"].sched_dt.min()


# ---------- predictor input handling
def test_valid_row_scores_in_unit_interval(bundle):
    out = predict(pd.DataFrame([GOOD]), bundle)
    assert 0 <= out.p_delay[0] <= 1 and out.warnings[0] == ""


def test_missing_required_column_raises(bundle):
    with pytest.raises(InputError, match="carrier"):
        predict(pd.DataFrame([{k: v for k, v in GOOD.items() if k != "carrier"}]), bundle)


def test_empty_input_raises(bundle):
    with pytest.raises(InputError):
        predict(pd.DataFrame(columns=list(GOOD)), bundle)


def test_unknown_carrier_is_scored_with_warning(bundle):
    out = predict(pd.DataFrame([{**GOOD, "carrier": "ZZ"}]), bundle)
    assert out.p_delay.notna()[0] and "unknown carrier" in out.warnings[0]


def test_non_numeric_and_out_of_range_become_missing(bundle):
    out = predict(pd.DataFrame([{**GOOD, "wx_temp": "hot", "wx_humid": 250}]), bundle)
    assert out.p_delay.notna()[0]
    assert "wx_temp not numeric" in out.warnings[0] and "wx_humid out of range" in out.warnings[0]


def test_optional_features_may_be_absent(bundle):
    minimal = {k: GOOD[k] for k in ["carrier", "origin", "dest", "month", "dow", "sched_hour", "distance"]}
    out = predict(pd.DataFrame([minimal]), bundle)
    assert out.p_delay.notna()[0]


def test_non_nyc_origin_rejected(bundle):
    out = predict(pd.DataFrame([{**GOOD, "origin": "BOS"}, GOOD]), bundle)
    assert np.isnan(out.p_delay[0]) and "REJECTED" in out.warnings[0]
    assert out.p_delay.notna()[1]


def test_lowercase_and_whitespace_normalised(bundle):
    out = predict(pd.DataFrame([{**GOOD, "carrier": " b6 ", "origin": "jfk"}]), bundle)
    assert out.warnings[0] == ""


def test_cli_bad_file_returns_error_code(tmp_path):
    bad = tmp_path / "bad.csv"; bad.write_text("")
    assert main([str(bad)]) == 2
    assert main([str(tmp_path / "does_not_exist.csv")]) == 2
