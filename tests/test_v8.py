"""Rule-level checks for the v8 strategies (pre-registered semantics,
docs/research/PREREGISTRATION_v8.md)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.offsets import CustomBusinessDay

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy.library.archive.calendar_timing import Halloween, OpexWeek, in_halloween_season, in_opex_week  # noqa: E402
from strategy.library.archive.cross_sectional import MaxLottery  # noqa: E402
from strategy.library.archive.lead_lag import peer_scores  # noqa: E402
from strategy.library.cross_sectional import EqualWeight, Momentum, MomentumState  # noqa: E402
from strategy.library.event_calendar import earn_days  # noqa: E402
from strategy.library.event_premia import FridayDrift, friday_events, most_recent_slots  # noqa: E402
from strategy.library.fundamentals import magic_formula_picks  # noqa: E402
from strategy.library.lead_lag import sector_lead_lag_row  # noqa: E402
from strategy.library.market_timing import NYSECalendar  # noqa: E402
from tests.test_strategies import make_panel  # noqa: E402


class SpyPanel:
    """SPY only, on real NYSE sessions."""
    def __init__(self, start, end):
        idx = pd.date_range(start, end, freq=CustomBusinessDay(calendar=NYSECalendar()))
        self.close = pd.DataFrame({"SPY": 100.0}, index=idx)


class P:
    """Always-eligible names A..E plus SPY on weekdays."""
    def __init__(self, n=400, index=None):
        idx = index if index is not None else pd.bdate_range("2010-01-04", periods=n)
        cols = ["A", "B", "C", "D", "E", "SPY"]
        self.close = pd.DataFrame(100.0, index=idx, columns=cols)
        self.volume = pd.DataFrame(1e6, index=idx, columns=cols)
        self.membership = pd.DataFrame(True, index=idx, columns=cols)
        self.membership["SPY"] = False
        self.sectors = {c: "Tech" for c in cols}

    def returns(self, kind="cc"):
        return self.close.pct_change(fill_method=None)


def _earned_sessions(strat, panel):
    """Sessions on which the SPY position is earned (target at t earns on earn_days[t])."""
    w = strat.generate(panel, {"execution_lag": 1}).targets["SPY"].ffill().fillna(0.0)
    ed = earn_days(panel.close.index, 1)
    return pd.DatetimeIndex(ed[(w > 0).to_numpy()])


# ── opex_week / halloween ────────────────────────────────────────────────────

def test_opex_week_dates():
    d = pd.DatetimeIndex(["2026-11-13", "2026-11-16", "2026-11-20", "2026-11-23", "2026-05-11",
                          "2026-05-15", "2026-05-18"])
    # Nov 2026: third Friday is the 20th; May 2026: third Friday is the 15th
    assert list(in_opex_week(d)) == [False, True, True, False, True, True, False]


def test_opex_week_earns_the_right_sessions_with_a_holiday():
    # April 2019: the third Friday (Apr 19) is Good Friday, so the week is Mon-Thu
    p = SpyPanel("2019-03-01", "2019-05-31")
    earned = _earned_sessions(OpexWeek(), p)
    april = earned[(earned.month == 4) & (earned.year == 2019)]
    assert list(april.strftime("%m-%d")) == ["04-15", "04-16", "04-17", "04-18"]
    may = earned[(earned.month == 5) & (earned.year == 2019)]
    assert list(may.strftime("%m-%d")) == ["05-13", "05-14", "05-15", "05-16", "05-17"]


def test_halloween_months():
    d = pd.date_range("2019-01-15", periods=12, freq="MS") + pd.Timedelta(days=14)
    assert list(in_halloween_season(d)) == [m in (11, 12, 1, 2, 3, 4) for m in d.month]
    p = SpyPanel("2019-04-01", "2019-12-31")
    earned = _earned_sessions(Halloween(), p)
    assert earned[earned.month == 4].max() == pd.Timestamp("2019-04-30")
    assert not earned[(earned.month >= 5) & (earned.month <= 10)].size
    assert earned[earned.month == 11].min() == pd.Timestamp("2019-11-01")


# ── friday_drift ─────────────────────────────────────────────────────────────

def test_friday_filter_uses_d0_weekday():
    # Mon 2019-01-21 (MLK) is not a session: an EAR stored Tue 22nd has d0 = Fri 18th
    idx = pd.DatetimeIndex(["2019-01-17", "2019-01-18", "2019-01-22", "2019-01-23", "2019-01-25",
                            "2019-01-28"])
    ear = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    ear.loc["2019-01-22", "A"] = 0.05     # d0 Friday, big: kept
    ear.loc["2019-01-22", "B"] = 0.01     # d0 Friday, below +2%: dropped
    ear.loc["2019-01-25", "B"] = 0.05     # stored Fri, d0 Wed: dropped
    ear.loc["2019-01-28", "A"] = 0.03     # stored Mon, d0 Fri: kept
    hits = friday_events(ear, 0.02)
    assert hits.notna().sum().sum() == 2
    assert hits.loc["2019-01-22", "A"] == 0.05 and hits.loc["2019-01-28", "A"] == 0.03
    other = friday_events(ear, 0.02, friday=False)
    assert other.notna().sum().sum() == 1 and other.loc["2019-01-25", "B"] == 0.05


def test_friday_drift_holds_60_sessions_in_5pct_slots():
    p = P()
    ear = pd.DataFrame(np.nan, index=p.close.index, columns=p.close.columns)
    stored = 300
    assert p.close.index[stored - 1].day_of_week == 4    # d0 = 2011-02-25, a Friday
    ear.iloc[stored, 0] = 0.04
    sig = FridayDrift().generate(p, {"earnings_ear": ear})
    held = sig.targets["A"].ffill().fillna(0)
    on = np.flatnonzero(held.to_numpy() > 0)
    assert on[0] == stored and on[-1] == stored + 59
    assert held.iloc[stored] == pytest.approx(0.05)
    assert sig.targets["SPY"].ffill().iloc[stored] == pytest.approx(0.95)


def test_most_recent_slots_cap_and_ties():
    idx = pd.RangeIndex(1)
    k = pd.DataFrame([[0, 1, 1, 2]], index=idx, columns=list("abcd"), dtype=float)
    size = pd.DataFrame([[0.1, 0.03, 0.09, 0.5]], index=idx, columns=list("abcd"))
    keep = most_recent_slots(k, size, k >= 0, max_names=2)
    assert list(keep.iloc[0]) == [True, False, True, False]


# ── magic_formula ────────────────────────────────────────────────────────────

def test_magic_formula_exclusions_and_rank_sum():
    names = ["BANK", "UTIL", "NEG", "NOROA", "X", "Y", "Z"]
    sectors = {"BANK": "Financials", "UTIL": "Utilities"}
    ey = pd.Series([0.20, 0.20, -0.05, 0.15, 0.10, 0.08, 0.06], index=names)
    roa = pd.Series([0.30, 0.30, 0.30, np.nan, 0.05, 0.10, 0.07], index=names)
    ok = pd.Series(True, index=names)
    picks = magic_formula_picks(ey, roa, ok, sectors, n=3)
    # X: ey rank 1 + roa rank 3 = 4; Y: 2 + 1 = 3; Z: 3 + 2 = 5
    assert picks == ["Y", "X", "Z"]
    # tie on the rank sum -> higher earnings yield first
    picks = magic_formula_picks(pd.Series([0.1, 0.2], index=["P", "Q"]),
                                pd.Series([0.2, 0.1], index=["P", "Q"]),
                                pd.Series(True, index=["P", "Q"]), {}, n=1)
    assert picks == ["Q"]


# ── max_lottery ──────────────────────────────────────────────────────────────

def test_max_lottery_is_dollar_neutral_and_shorts_lotteries():
    panel = make_panel()
    sig = MaxLottery().generate(panel)
    rows = sig.targets.dropna(how="all")
    rows = rows[rows.abs().sum(axis=1) > 0]
    assert len(rows) > 0
    assert np.allclose(rows.sum(axis=1), 0.0)
    assert np.allclose(rows.clip(lower=0).sum(axis=1), 1.0)
    assert np.allclose(rows.clip(upper=0).sum(axis=1), -1.0)
    mx = panel.returns("cc").rolling(21, min_periods=21).max()
    t = rows.index[-1]
    longs, shorts = rows.loc[t][rows.loc[t] > 0].index, rows.loc[t][rows.loc[t] < 0].index
    assert mx.loc[t, longs].max() < mx.loc[t, shorts].min()


# ── size_lead_lag ────────────────────────────────────────────────────────────

def _sector_case():
    names = [f"T{i}" for i in range(3)] + [f"H{i}" for i in range(3)] + ["U0", "U1", "U2", "SPY"]
    sectors = {**{n: "Tech" for n in names[:3]}, **{n: "Health" for n in names[3:6]},
               "U0": "Unknown", "U1": "Unknown", "U2": "Unknown", "SPY": "Index"}
    ok = pd.Series(True, index=names)
    ok["SPY"] = False
    dv = pd.Series([3, 2, 1, 3, 2, 1, 3, 2, 1, 9], index=names, dtype=float)
    return names, sectors, ok, dv


def test_size_lead_lag_falls_back_to_spy():
    names, sectors, ok, dv = _sector_case()
    ret = pd.Series(0.0, index=names)
    ret[["T0", "H0"]] = -0.01                  # leaders lag SPY (0%)
    ret["U0"] = 0.10                           # "Unknown" is not a GICS sector
    row, chosen = sector_lead_lag_row(ok, dv, ret, 0.0, sectors)
    assert chosen == [] and row["SPY"] == 1.0 and row.drop("SPY").abs().sum() == 0


def test_size_lead_lag_buys_laggers_of_best_sectors():
    names, sectors, ok, dv = _sector_case()
    ret = pd.Series(0.0, index=names)
    ret["T0"], ret["H0"] = 0.03, 0.01
    row, chosen = sector_lead_lag_row(ok, dv, ret, 0.005, sectors, top_sectors=1)
    assert chosen == ["Tech"] and row["T2"] == 1.0 and row.sum() == 1.0
    row, chosen = sector_lead_lag_row(ok, dv, ret, 0.005, sectors, top_sectors=2)
    assert chosen == ["Tech", "Health"] and row["T2"] == row["H2"] == 0.5


# ── peer_momentum ────────────────────────────────────────────────────────────

def test_peer_momentum_excludes_own_return():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.01, (250, 2))
    noise = rng.normal(0, 0.002, (250, 4))
    # A, B follow factor 0; C, D follow factor 1
    rets = pd.DataFrame(np.column_stack([base[:, 0] + noise[:, 0], base[:, 0] + noise[:, 1],
                                         base[:, 1] + noise[:, 2], base[:, 1] + noise[:, 3]]),
                        columns=list("ABCD"))
    ok = pd.Series(True, index=list("ABCD"))
    recent = pd.Series([0.50, 0.02, -0.03, 0.04], index=list("ABCD"))
    s = peer_scores(rets, ok, recent, n_peers=1, min_obs=200)
    assert s["A"] == pytest.approx(0.02) and s["B"] == pytest.approx(0.50)
    assert s["C"] == pytest.approx(0.04) and s["D"] == pytest.approx(-0.03)
    # too few common observations -> no score
    assert peer_scores(rets.iloc[:150], ok, recent, n_peers=1, min_obs=200).isna().all()


# ── momentum_state ───────────────────────────────────────────────────────────

def test_momentum_state_switches_books():
    panel = make_panel()
    sig = MomentumState(state_window=120).generate(panel)
    mom = Momentum().generate(panel).targets.fillna(0.0)
    ew = EqualWeight().generate(panel).targets.fillna(0.0)
    spy = panel.close["SPY"]
    up = spy / spy.shift(120) - 1 > 0
    rows = sig.targets.dropna(how="all").index
    assert up[rows].any() and (~up[rows]).any()
    for t in rows:
        expected = mom.loc[t] if up[t] else ew.loc[t]
        pd.testing.assert_series_equal(sig.targets.loc[t], expected, check_names=False)
