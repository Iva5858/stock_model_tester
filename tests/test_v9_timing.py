"""Rule-level tests for the suite v9 SPY timing strategies (trials 200-204). Offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.cftc_cot import parse_cot_text, release_dates  # noqa: E402
from experiments.provider_timing_v9 import (align_claims, align_cot, claims_signal,  # noqa: E402
                                            cot_signal, trailing_percentile)
from strategy.library import get_strategy  # noqa: E402
from strategy.library.timing_v9 import (breadth, curve_exposure, near_new_moon, new_moons,  # noqa: E402
                                        threshold_exposure, uninversion_triggers)
from tests.test_strategies import make_panel  # noqa: E402


# ── claims (200) ─────────────────────────────────────────────────────────────

def test_claims_signal_and_twenty_percent_rule():
    weeks = pd.date_range("2019-01-05", periods=60, freq="W-SAT")
    claims = pd.Series(200_000.0, index=weeks)
    claims.iloc[56:] = 300_000.0                       # last four weeks jump 50%
    x = claims_signal(claims)
    assert x.iloc[:55].isna().all()                    # 4-week average + 52 previous weeks needed
    assert x.iloc[55] == pytest.approx(0.0)
    assert x.iloc[56] == pytest.approx(0.125)          # (3x200k + 300k)/4 / 200k - 1
    assert x.iloc[57] == pytest.approx(0.25)
    expo = threshold_exposure(x, 0.20, 0.3, high_is_bad=True)
    assert expo.iloc[56] == 1.0 and expo.iloc[57] == 0.3 and expo.iloc[59] == 0.3
    # exactly at the threshold counts as bad
    assert threshold_exposure(pd.Series([0.2]), 0.2, 0.3, True).iloc[0] == 0.3


def test_claims_publication_lag_thursday_release():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31")
    sat = pd.Timestamp("2024-01-06")
    sig = pd.Series([0.5, 0.7], index=[sat, sat + pd.Timedelta(days=7)])
    out = align_claims(sig, sessions)
    assert out.loc[:"2024-01-10"].isna().all()         # not before Thursday S + 5
    assert out.loc["2024-01-11"] == 0.5
    assert out.loc["2024-01-17"] == 0.5 and out.loc["2024-01-18"] == 0.7
    # a Thursday holiday: usable from the next session on or after S + 5
    hol = sessions.drop(pd.Timestamp("2024-01-11"))
    assert align_claims(sig, hol).loc["2024-01-12"] == 0.5


# ── yield curve (201) ────────────────────────────────────────────────────────

def test_uninversion_needs_twenty_inverted_sessions_and_holds_252():
    idx = pd.bdate_range("2000-01-03", periods=700)
    spread = pd.Series(np.r_[np.full(100, 1.0), np.full(60, -1.0), np.full(540, 1.0)], index=idx)
    trig = uninversion_triggers(spread)
    # the 20-session average turns >= 0 on the 10th positive session (10 x 1 + 10 x -1 = 0)
    assert trig.sum() == 1 and trig.iloc[169]
    expo = curve_exposure(spread)
    assert expo.iloc[:19].isna().all() and expo.iloc[19] == 1.0
    assert (expo.iloc[169:169 + 252] == 0.3).all()
    assert expo.iloc[168] == 1.0 and expo.iloc[169 + 252] == 1.0


def test_short_inversion_does_not_trigger():
    idx = pd.bdate_range("2000-01-03", periods=200)
    # a 10-session dip makes the 20-session average negative for fewer than 20 sessions
    spread = pd.Series(np.r_[np.full(60, 1.0), np.full(10, -3.0), np.full(130, 1.0)], index=idx)
    avg = spread.rolling(20).mean()
    assert 0 < int((avg < 0).sum()) < 20
    assert not uninversion_triggers(spread).any()
    assert (curve_exposure(spread).dropna() == 1.0).all()


# ── COT (202) ────────────────────────────────────────────────────────────────

def test_trailing_percentile():
    x = pd.Series([3.0, 1.0, 2.0, 0.5, 5.0])
    p = trailing_percentile(x, window=3)
    assert p.iloc[:2].isna().all()
    assert p.iloc[2] == pytest.approx(2 / 3)
    assert p.iloc[3] == pytest.approx(1 / 3)
    assert p.iloc[4] == pytest.approx(1.0)
    expo = threshold_exposure(pd.Series([0.19, 0.2, 0.9]), 0.2, 0.5, high_is_bad=False)
    assert list(expo) == [0.5, 1.0, 1.0]


def test_cot_release_dates_and_session_timing():
    rel = release_dates(pd.DatetimeIndex(["2024-01-09", "2024-11-26", "2025-10-07", "2018-12-24"]))
    assert rel[0] == pd.Timestamp("2024-01-12")      # Friday after the Tuesday
    assert rel[1] == pd.Timestamp("2024-12-02")      # Thanksgiving week: Monday
    assert rel[2] == pd.Timestamp("2025-11-21")      # 2025 shutdown catch-up table
    assert rel[3] == pd.Timestamp("2019-02-01")      # 2019 shutdown backlog
    reports = pd.DataFrame({"noncomm_long": [60.0, 50.0], "noncomm_short": [40.0, 50.0],
                            "open_interest": [100.0, 100.0]},
                           index=pd.DatetimeIndex(["2024-01-09", "2024-01-16"]))
    reports["release_date"] = release_dates(reports.index)
    sig = cot_signal(reports, window=1)
    assert list(sig["net"]) == [0.2, 0.0]
    sessions = pd.bdate_range("2024-01-08", "2024-01-31").drop(pd.Timestamp("2024-01-15"))  # MLK day
    out = align_cot(sig, sessions)
    assert out["net"].loc[:"2024-01-12"].isna().all()  # released Friday 15:30: not usable that day
    assert out["net"].loc["2024-01-16"] == 0.2          # first session after the Friday (Monday is a holiday)
    assert out["net"].loc["2024-01-19"] == 0.2 and out["net"].loc["2024-01-22"] == 0.0


def test_parse_cot_text_selects_columns():
    text = ('"Market and Exchange Names","As of Date in Form YYMMDD","As of Date in Form YYYY-MM-DD",'
            '"CFTC Contract Market Code","Open Interest (All)","Noncommercial Positions-Long (All)",'
            '"Noncommercial Positions-Short (All)"\n'
            '"E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",240109,2024-01-09,13874A,  2000,   700,   300\n')
    df = parse_cot_text(text)
    row = df.iloc[0]
    assert row["code"] == "13874A" and row["open_interest"] == 2000 and row["noncomm_short"] == 300
    assert row["report_date"] == pd.Timestamp("2024-01-09")


# ── lunar (203) ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("known", ["2000-01-06", "2017-08-21", "2024-01-11", "2024-04-08", "2024-10-02"])
def test_new_moons_match_known_dates(known):
    moons = new_moons("1999-01-01", "2026-12-31").normalize()
    gap = np.abs((moons - pd.Timestamp(known)).days).min()
    assert gap <= 1


def test_new_moon_window_is_seven_days():
    nm = pd.Timestamp("2000-01-06")
    dates = pd.DatetimeIndex([nm + pd.Timedelta(days=d) for d in (-8, -7, 0, 7, 8, 14)])
    assert list(near_new_moon(dates)) == [False, True, True, True, False, False]


def test_lunar_holds_spy_around_new_moons():
    panel = make_panel(n_days=400, n_stocks=5, seed=1)
    t = get_strategy("lunar")().generate(panel, {"execution_lag": 1}).targets["SPY"].ffill()
    assert set(t.unique()) == {0.0, 1.0}
    assert 0.4 < t.mean() < 0.6                                  # 15 of ~29.5 days


# ── breadth (204) ────────────────────────────────────────────────────────────

def test_breadth_threshold():
    panel = make_panel(n_days=400, n_stocks=10, seed=2)
    b = breadth(panel, sma=200)
    assert b.iloc[:251].isna().all() and b.dropna().between(0, 1).all()
    t = get_strategy("breadth_timing")().generate(panel, {}).targets
    assert (t.drop(columns="SPY").dropna(how="all") == 0).all().all()   # trades SPY only
    expo = threshold_exposure(pd.Series([0.39, 0.40, 0.8]), 0.40, 0.3, high_is_bad=False)
    assert list(expo) == [0.3, 1.0, 1.0]
    # hand check: one row of the breadth
    close, valid = panel.close, b.dropna().index[-1]
    sma = close.rolling(200).mean().loc[valid]
    members = [c for c in close.columns if c != "SPY"]
    assert b.loc[valid] == pytest.approx(float((close.loc[valid, members] > sma[members]).mean()))
