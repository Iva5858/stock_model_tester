"""SPY timing rules of suite v10 (trials 208-209, docs/research/PREREGISTRATION_v10.md, section A).
``fomc_cycle`` (trial 208) was archived after the holdout: strategy/library/archive/fomc_cycle.py.

- ``oil_timing``: at the first session of each month, 50% SPY for the month
  when WTI rose over the previous calendar month, else 100%.

It trades only when the exposure changes. The oil publication lag is applied
by the provider (experiments/provider_oil.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, rebalance_mask, register_strategy
from .market_timing import _single_asset_frame
from .vol_regime import _on_change


# ── rule helpers (pure functions, tested in tests/test_v10_timing.py) ────────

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
