"""SPY timing rules of suite v10 (trials 208-209, docs/research/PREREGISTRATION_v10.md, section A).

- ``fomc_cycle``: SPY on sessions in even weeks of the FOMC cycle (weeks 0, 2,
  4, 6, ... after a scheduled announcement), T-bills in odd weeks. The
  schedule is known in advance, so targets are planned a session ahead with
  ``earn_days`` like ``turn_of_month``.
- ``oil_timing``: at the first session of each month, 50% SPY for the month
  when WTI rose over the previous calendar month, else 100%.

Both trade only when the exposure changes. The oil publication lag is applied
by the provider (experiments/provider_oil.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, rebalance_mask, register_strategy
from .event_calendar import _calendar, earn_days
from .market_timing import _single_asset_frame
from .vol_regime import _on_change


# ── rule helpers (pure functions, tested in tests/test_v10_timing.py) ────────

def fomc_cycle_week(sessions: pd.DatetimeIndex, announcements: pd.DatetimeIndex) -> pd.Series:
    """Cycle week w = floor((d + 1) / 5) for each session, where d is the number
    of sessions since the most recent announcement session (d = 0 on it).
    The session before an announcement has d = -1 relative to that
    announcement, so it is week 0 of the next cycle. NaN before the first
    announcement. An announcement on a non-session maps to the next session.
    """
    sessions = pd.DatetimeIndex(sessions)
    ann = pd.DatetimeIndex(announcements).sort_values()
    pos = np.unique(sessions.searchsorted(ann, side="left"))
    is_ann = np.zeros(len(sessions) + 1, dtype=bool)
    is_ann[pos[pos < len(sessions)]] = True
    i = np.arange(len(sessions))
    # latest announcement position <= i + 1 (the next session counts)
    last = np.where(is_ann[1:], i + 1, np.where(is_ann[:-1], i, -1))
    last = pd.Series(last, dtype=float).replace(-1, np.nan).ffill().to_numpy()
    d = i - last
    return pd.Series(np.floor((d + 1) / 5), index=sessions)


def fomc_cycle_exposure(index: pd.DatetimeIndex, announcements: pd.DatetimeIndex, lag: int) -> pd.Series:
    """1.0 if the session a target set at the close of each date earns on lies
    in an even cycle week, 0.0 if odd, NaN before the first announcement."""
    index = pd.DatetimeIndex(index)
    ann = pd.DatetimeIndex(announcements)
    start = min(index[0], ann.min()) if len(ann) else index[0]
    cal = _calendar(pd.DatetimeIndex([start, index[-1]]))
    week = fomc_cycle_week(cal, ann)
    w = week.reindex(earn_days(index, lag)).to_numpy()
    return pd.Series(np.where(np.isnan(w), np.nan, (w % 2 == 0).astype(float)), index=index)


def oil_monthly_change(obs: pd.DataFrame, decision_dates: pd.DatetimeIndex) -> pd.Series:
    """r at each decision date t: last observation of the previous calendar
    month / last observation of the month before that - 1, using only
    observations usable by t (``obs`` columns ``price`` and ``usable``, index =
    observation date). NaN when either price is missing or not positive."""
    obs = obs.dropna(subset=["price"]).sort_index()
    out = pd.Series(np.nan, index=pd.DatetimeIndex(decision_dates), dtype=float)
    if obs.empty:
        return out
    months = obs.index.to_period("M")
    usable = pd.DatetimeIndex(obs["usable"])
    for t in out.index:
        m = t.to_period("M")
        known = np.asarray(usable <= t)
        p1 = obs["price"][known & (months == m - 1)]
        p2 = obs["price"][known & (months == m - 2)]
        if len(p1) and len(p2) and p1.iloc[-1] > 0 and p2.iloc[-1] > 0:
            out[t] = p1.iloc[-1] / p2.iloc[-1] - 1.0
    return out


def oil_exposure(obs: pd.DataFrame, index: pd.DatetimeIndex, low: float = 0.5) -> pd.Series:
    """Set at the first session of each month and held: ``low`` when r > 0,
    else 1.0 (also when r cannot be computed)."""
    index = pd.DatetimeIndex(index)
    mask = rebalance_mask(index, "M")
    first = index[mask.to_numpy()]
    r = oil_monthly_change(obs, first)
    monthly = pd.Series(np.where(r > 0, low, 1.0), index=first)
    return monthly.reindex(index).ffill()


# ── offline stand-ins (tests only): fixed calendar / past SPY prices ─────────

def _fake_oil(panel) -> pd.DataFrame:
    c = panel.close["SPY"]
    price = 50.0 * (1.0 + 5.0 * (c / c.shift(15) - 1.0))   # past prices only; can turn negative
    idx = panel.close.index
    usable = pd.Series(idx, index=idx).shift(-1)            # next session (NaT at the end)
    return pd.DataFrame({"price": price, "usable": usable})


# ── strategies ───────────────────────────────────────────────────────────────

class _V10Timing(BaseStrategy):
    default_universe = "spy"
    grid: dict = {}

    def _signal(self, panel, expo: pd.Series, **diag) -> StrategySignal:
        asset = self.params["asset"]
        if asset not in panel.close.columns:
            raise ValueError(f"{type(self).__name__} needs {asset} in the panel")
        expo = expo.reindex(panel.close.index)
        return StrategySignal(_single_asset_frame(panel, asset, _on_change(expo)), diagnostics=diag)


@register_strategy("fomc_cycle")
class FOMCCycle(_V10Timing):
    description = ("Hold SPY in even weeks of the FOMC cycle (w = floor((d+1)/5), d = sessions since the latest "
                   "scheduled announcement; the session before one is week 0), T-bills in odd weeks; planned "
                   "a session ahead, trades on change (pre-registered v10, trial 208).")
    reference = ("Cieslak, Morse & Vissing-Jorgensen (2019) 'Stock Returns over the FOMC Cycle', "
                 "J. of Finance")
    requires = ("fomc_days",)
    defaults = {"asset": "SPY"}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        idx = panel.close.index
        return {"fomc_days": pd.bdate_range(idx[0], idx[-1] + pd.Timedelta(days=120), freq="33B")}

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        lag = int(inputs.get("execution_lag", 1))
        expo = fomc_cycle_exposure(panel.close.index, pd.DatetimeIndex(inputs["fomc_days"]), lag)
        valid = expo.dropna()
        return self._signal(panel, expo, pct_time_invested=float(valid.mean()) if len(valid) else 0.0)


@register_strategy("oil_timing")
class OilTiming(_V10Timing):
    description = ("Monthly (first session): 0.5 SPY / 0.5 T-bills when WTI (FRED DCOILWTICO, lagged one "
                   "session) rose over the previous calendar month, else 1.0 SPY; trades on change "
                   "(pre-registered v10, trial 209).")
    reference = ("Driesprong, Jacobsen & Maat (2008) 'Striking Oil: Another Puzzle?', "
                 "J. of Financial Economics")
    requires = ("oil_price",)
    defaults = {"asset": "SPY", "low_exposure": 0.5}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"oil_price": _fake_oil(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        expo = oil_exposure(inputs["oil_price"], panel.close.index, self.params["low_exposure"])
        first = expo[rebalance_mask(panel.close.index, "M").to_numpy()]
        return self._signal(panel, expo,
                            pct_months_low=float((first == self.params["low_exposure"]).mean())
                            if len(first) else 0.0)
