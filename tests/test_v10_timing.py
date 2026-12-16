"""Rule-level tests for the suite v10 SPY timing strategies (trials 208-209). Offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.provider_oil import oil_observations  # noqa: E402
from strategy.library import get_strategy  # noqa: E402
from strategy.library.event_calendar import earn_days  # noqa: E402
from strategy.library.archive.fomc_cycle import fomc_cycle_exposure, fomc_cycle_week  # noqa: E402
from strategy.library.timing_v10 import oil_exposure, oil_monthly_change  # noqa: E402
from tests.test_strategies import make_panel  # noqa: E402


def _changes_only(name: str, n_days: int = 400):
    panel = make_panel(n_days=n_days)
    strat = get_strategy(name)()
    inputs = {"execution_lag": 1, **strat.example_inputs(panel)}
    return panel, inputs, strat.generate(panel, inputs).targets


# ── FOMC cycle (208) ─────────────────────────────────────────────────────────

def test_cycle_week_arithmetic_on_hand_built_calendar():
    sessions = pd.bdate_range("2021-01-04", periods=60)
    ann = sessions[[5, 35]]
    w = fomc_cycle_week(sessions, ann)
    assert w.iloc[:4].isna().all()                     # before the first cycle is known
    assert w.iloc[4] == 0                              # session before the announcement: week 0
    assert w.iloc[5] == 0 and w.iloc[8] == 0           # d = 0..3
    assert (w.iloc[9:14] == 1).all()                   # d = 4..8 -> week 1
    assert (w.iloc[14:19] == 2).all()                  # d = 9..13 -> week 2
    assert w.iloc[33] == 5                             # d = 28
    assert w.iloc[34] == 0                             # day before the next announcement
    assert w.iloc[35] == 0 and w.iloc[39] == 1         # the new cycle restarts


def test_cycle_week_announcement_on_non_session_maps_forward():
    sessions = pd.bdate_range("2021-01-04", periods=20)
    w = fomc_cycle_week(sessions, pd.DatetimeIndex(["2021-01-09"]))   # a Saturday -> Monday 11th
    assert w.loc["2021-01-08"] == 0 and w.loc["2021-01-11"] == 0
    assert w.loc["2021-01-15"] == 1                    # d = 4


def test_fomc_targets_are_planned_ahead():
    idx = pd.bdate_range("2023-01-03", "2023-12-29")
    ann = pd.DatetimeIndex(["2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26",
                            "2023-09-20", "2023-11-01", "2023-12-13", "2024-01-31"])
    expo = fomc_cycle_exposure(idx, ann, lag=1)
    ed = earn_days(idx, 1)
    # a target set at the close of t is for the second NYSE session after t
    assert ed[idx.get_loc(pd.Timestamp("2023-03-17"))] == pd.Timestamp("2023-03-21")
    assert expo.loc["2023-03-17"] == 1.0               # earns 21 March: day before announcement, week 0
    assert expo.loc["2023-03-23"] == 1.0               # earns 27 March, d = 3 -> week 0
    assert expo.loc["2023-03-24"] == 0.0               # earns 28 March, d = 4 -> week 1
    assert expo.loc["2023-03-30"] == 0.0               # earns 3 April, d = 8 -> week 1
    assert expo.loc["2023-03-31"] == 1.0               # earns 4 April, d = 9 -> week 2
    # Good Friday (7 April) is not a session: earns 11 April, d = 13 -> week 2
    assert ed[idx.get_loc(pd.Timestamp("2023-04-06"))] == pd.Timestamp("2023-04-11")
    assert expo.loc["2023-04-06"] == 1.0
    # undefined until the first known meeting: 27 January earns 31 January, the day before it
    assert expo.loc[:"2023-01-26"].isna().all() and expo.loc["2023-01-27":].notna().all()
    # a meeting only affects targets that earn from the session before it (8 Dec earns 12 Dec)
    cut = fomc_cycle_exposure(idx, ann[ann < "2023-12-13"], lag=1).fillna(-1)
    assert (cut.loc[:"2023-12-07"] == expo.fillna(-1).loc[:"2023-12-07"]).all()
    assert cut.loc["2023-12-08"] != expo.loc["2023-12-08"]


def test_fomc_cycle_strategy_trades_on_change_only():
    panel, inputs, t = _changes_only("fomc_cycle")
    expo = fomc_cycle_exposure(panel.close.index, inputs["fomc_days"], 1)
    rows = t["SPY"].dropna()
    assert set(rows.unique()) <= {0.0, 1.0}
    assert (rows.diff().iloc[1:] != 0).all()           # every emitted target is a change
    assert (rows == expo.loc[rows.index]).all()
    assert len(rows) == 1 + int((expo.dropna().diff().iloc[1:] != 0).sum())


# ── oil (209) ────────────────────────────────────────────────────────────────

def test_oil_observations_one_session_lag():
    sessions = pd.bdate_range("2020-01-27", "2020-02-07")
    raw = pd.Series([50.0, np.nan, 52.0], index=pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-07"]))
    obs = oil_observations(raw, sessions)
    assert list(obs.index) == [pd.Timestamp("2020-01-30"), pd.Timestamp("2020-02-07")]   # NaN dropped
    assert obs.loc["2020-01-30", "usable"] == pd.Timestamp("2020-01-31")
    assert pd.isna(obs.loc["2020-02-07", "usable"])    # past the end of the panel


def _obs(prices: dict) -> pd.DataFrame:
    s = pd.Series(prices, dtype=float)
    s.index = pd.DatetimeIndex(s.index)
    return oil_observations(s, pd.bdate_range("2019-11-01", "2020-12-31"))


def test_oil_month_over_month_signal():
    obs = _obs({"2020-01-15": 40.0, "2020-01-31": 50.0, "2020-02-14": 70.0, "2020-02-28": 55.0,
                "2020-03-31": 44.0})
    r = oil_monthly_change(obs, pd.DatetimeIndex(["2020-02-03", "2020-03-02", "2020-04-01"]))
    assert np.isnan(r.iloc[0])                         # no December observation
    assert r.iloc[1] == pytest.approx(55.0 / 50.0 - 1)  # last of February / last of January
    assert r.iloc[2] == pytest.approx(44.0 / 55.0 - 1)


def test_oil_uses_only_usable_observations():
    obs = _obs({"2020-01-31": 50.0, "2020-02-27": 60.0, "2020-02-28": 40.0})
    # the 28 February print is usable from 2 March, the first session of March
    assert oil_monthly_change(obs, pd.DatetimeIndex(["2020-03-02"])).iloc[0] == pytest.approx(40 / 50 - 1)
    late = obs.copy()
    late.loc["2020-02-28", "usable"] = pd.Timestamp("2020-03-03")
    # if it were only usable later, the last known February print is used
    assert oil_monthly_change(late, pd.DatetimeIndex(["2020-03-02"])).iloc[0] == pytest.approx(0.2)


def test_oil_negative_and_zero_prices_mean_full_exposure():
    obs = _obs({"2020-01-31": 50.0, "2020-02-28": -5.0, "2020-03-31": 0.0, "2020-04-30": 20.0,
                "2020-05-29": 30.0})
    r = oil_monthly_change(obs, pd.DatetimeIndex(["2020-03-02", "2020-04-01", "2020-05-01", "2020-06-01"]))
    assert r.iloc[:3].isna().all()                     # a non-positive price on either side
    assert r.iloc[3] == pytest.approx(0.5)
    expo = oil_exposure(obs, pd.bdate_range("2020-02-03", "2020-06-30"))
    assert (expo.loc["2020-03-02":"2020-05-29"] == 1.0).all()
    assert (expo.loc["2020-06-01":] == 0.5).all()


def test_oil_rising_halves_exposure_for_the_month():
    obs = _obs({"2019-11-29": 55.0, "2019-12-31": 60.0, "2020-01-31": 50.0, "2020-02-28": 55.0,
                "2020-03-31": 60.0, "2020-04-30": 30.0, "2020-05-29": 35.0})
    expo = oil_exposure(obs, pd.bdate_range("2019-12-02", "2020-06-30"))
    assert expo.loc["2019-12-02":"2019-12-31"].isna().all()        # first decision is in the panel's
    assert (expo.loc["2020-01-02":"2020-01-31"] == 0.5).all()      # Dec rose (60/55)
    assert (expo.loc["2020-02-03":"2020-02-28"] == 1.0).all()      # Jan fell
    assert (expo.loc["2020-03-02":"2020-04-30"] == 0.5).all()      # Feb and Mar rose
    assert (expo.loc["2020-05-01":"2020-05-29"] == 1.0).all()      # Apr fell
    assert (expo.loc["2020-06-01":] == 0.5).all()


def test_oil_strategy_trades_on_change_only():
    panel, inputs, t = _changes_only("oil_timing", n_days=500)
    expo = oil_exposure(inputs["oil_price"], panel.close.index)
    rows = t["SPY"].dropna()
    assert set(rows.unique()) <= {0.5, 1.0} and len(rows) >= 3
    assert (rows.diff().iloc[1:] != 0).all()
    assert (rows == expo.loc[rows.index]).all()
    assert (t.drop(columns="SPY").loc[rows.index] == 0).all().all()
