"""Offline tests for the earnings-drift provider and strategies (no network)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sec_filings import parse_acceptance  # noqa: E402
from experiments.provider_earnings import ear_frame, event_day_positions  # noqa: E402
from strategy.library.earnings import drift_book, trailing_thresholds  # noqa: E402

# Trading days around Thanksgiving 2023 (Thu 23 Nov closed) and a weekend.
IDX = pd.DatetimeIndex(["2023-11-20", "2023-11-21", "2023-11-22", "2023-11-24",
                        "2023-11-27", "2023-11-28", "2023-11-29"])


def _pos(ts):
    return int(event_day_positions(pd.Series(pd.to_datetime([ts])), IDX)[0])


def test_d0_before_close_is_same_day():
    assert IDX[_pos("2023-11-21 08:30")] == pd.Timestamp("2023-11-21")
    assert IDX[_pos("2023-11-21 15:59:59")] == pd.Timestamp("2023-11-21")


def test_d0_after_close_is_next_session():
    assert IDX[_pos("2023-11-21 16:00")] == pd.Timestamp("2023-11-22")
    assert IDX[_pos("2023-11-21 16:05")] == pd.Timestamp("2023-11-22")
    # after the close on the day before a holiday -> the session after it
    assert IDX[_pos("2023-11-22 17:00")] == pd.Timestamp("2023-11-24")


def test_d0_weekend_and_holiday_go_to_next_session():
    assert IDX[_pos("2023-11-23 10:00")] == pd.Timestamp("2023-11-24")   # Thanksgiving, pre-close hour
    assert IDX[_pos("2023-11-25 10:00")] == pd.Timestamp("2023-11-27")   # Saturday
    assert IDX[_pos("2023-11-26 20:00")] == pd.Timestamp("2023-11-27")   # Sunday evening
    assert _pos("2023-11-29 16:30") == -1                                 # beyond the data


def test_acceptance_is_converted_from_utc_to_eastern():
    s = parse_acceptance(pd.Series(["2025-10-30T20:30:35.000Z", "2026-01-29T21:30:33.000Z"]))
    assert list(s.dt.hour) == [16, 16]


def test_ear_placed_on_d0_plus_1_and_deduplicated():
    rets = pd.DataFrame({"A": [0.0, 0.01, 0.02, 0.03, 0.04, 0.0, 0.0]}, index=IDX)
    mkt = pd.Series([0.0, 0.0, 0.005, 0.005, 0.005, 0.0, 0.0], index=IDX)
    events = pd.DataFrame({"ticker": ["A", "A"],
                           "accepted_et": pd.to_datetime(["2023-11-21 16:10",       # d0 = 22nd
                                                          "2023-11-24 09:00"])})    # 8-K/A, dropped
    ear, kept = ear_frame(events, rets, mkt)
    assert len(kept) == 1
    expected = (0.01 - 0) + (0.02 - 0.005) + (0.03 - 0.005)
    assert np.isclose(ear.loc["2023-11-24", "A"], expected)   # d0+1
    assert ear["A"].notna().sum() == 1


def test_ear_not_known_before_d0_plus_1_exists():
    rets = pd.DataFrame({"A": 0.01}, index=IDX)
    mkt = pd.Series(0.0, index=IDX)
    events = pd.DataFrame({"ticker": ["A"], "accepted_et": pd.to_datetime(["2023-11-29 09:00"])})
    ear, kept = ear_frame(events, rets, mkt)     # d0 = last row, d0+1 missing
    assert ear.isna().all().all() and kept.empty


def _ear_grid(n=400, m=4):
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(np.nan, index=idx, columns=[f"T{i}" for i in range(m)])


def test_threshold_is_point_in_time():
    ear = _ear_grid()
    rng = np.random.default_rng(0)
    for t in range(0, 400, 5):
        ear.iloc[t, t % 4] = rng.normal()
    full = trailing_thresholds(ear)
    trunc = trailing_thresholds(ear.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[:200], trunc)
    # manual check at one date: quantile of values known in rows t-251..t
    t = 300
    window = ear.iloc[t - 251:t + 1].stack().dropna().to_numpy()
    assert np.isclose(full["upper"].iloc[t], np.quantile(window, 0.8))
    assert np.isclose(full["lower"].iloc[t], np.quantile(window, 0.2))


def test_holding_period_is_60_sessions_and_equal_weight():
    ear = _ear_grid()
    # background EARs so the threshold is defined, all small
    for t in range(0, 100):
        ear.iloc[t, 3] = 0.0
    ear.iloc[100, 0] = 0.5      # big positive -> long T0
    ear.iloc[110, 1] = 0.6      # big positive -> long T1
    valid = pd.DataFrame(True, index=ear.index, columns=ear.columns)
    targets, side = drift_book(ear, valid, long_short=False)
    assert side["T0"].iloc[100:160].eq(1).all() and side["T0"].iloc[160] == 0
    assert side["T0"].iloc[99] == 0
    assert np.isclose(targets.loc[ear.index[100], "T0"], 1.0)
    assert np.isclose(targets.loc[ear.index[110], "T0"], 0.5)
    assert np.isclose(targets.loc[ear.index[160]].sum(), 1.0)          # T0 out, T1 alone
    assert np.isclose(targets.loc[ear.index[170]].abs().sum(), 0.0)    # book empty
    rows = targets.dropna(how="all").index
    assert list(rows) == [ear.index[i] for i in (100, 110, 160, 170)]


def test_long_short_legs_and_empty_leg():
    ear = _ear_grid()
    for t in range(0, 100):
        ear.iloc[t, 3] = 0.0
    ear.iloc[100, 0] = 0.5
    ear.iloc[105, 1] = -0.5
    ear.iloc[105, 2] = -0.4
    valid = pd.DataFrame(True, index=ear.index, columns=ear.columns)
    targets, _ = drift_book(ear, valid, long_short=True)
    r100 = targets.loc[ear.index[100]]
    assert np.isclose(r100["T0"], 0.5) and np.isclose(r100.abs().sum(), 0.5)   # short leg empty: 0
    r105 = targets.loc[ear.index[105]]
    assert np.isclose(r105["T0"], 0.5) and np.isclose(r105["T1"], -0.25) and np.isclose(r105["T2"], -0.25)
    assert np.isclose(r105.sum(), 0.0)


def test_ineligible_names_do_not_enter():
    ear = _ear_grid()
    for t in range(0, 100):
        ear.iloc[t, 3] = 0.0
    ear.iloc[100, 0] = 0.5
    valid = pd.DataFrame(True, index=ear.index, columns=ear.columns)
    valid["T0"] = False
    targets, side = drift_book(ear, valid, long_short=False)
    assert (side["T0"] == 0).all() and targets.dropna(how="all").empty
