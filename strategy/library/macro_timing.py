"""Macro market timing on SPY (pre-registered suite v6, rows 1-2).

- ``credit_timing``: Baa-Treasury credit spread (FRED BAA10Y; v6 deviation 1) versus its 126-session moving
  average (Gilchrist & Zakrajsek 2012; Philippon 2009).
- ``vrp_timing``: variance risk premium versus its expanding median
  (Bollerslev, Tauchen & Zhou 2009).

Both hold SPY at 1.0 in the "good" state and 0.5 SPY / 0.5 T-bills otherwise.
Rules are fixed by docs/research/PREREGISTRATION_v6.md; no grids.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, rebalance_mask, register_strategy
from .market_timing import _single_asset_frame
from .vol_regime import _fake_vix, _on_change


def _fake_hy(panel) -> pd.Series:
    """Offline stand-in for the lagged HY OAS (tests only): a spread that
    widens with SPY's past 63-day volatility, lagged one session."""
    r = panel.close["SPY"].pct_change(fill_method=None)
    spread = 3.0 + 100.0 * r.rolling(63, min_periods=30).std()
    return spread.shift(1)


def realised_variance(close: pd.Series, window: int = 21, periods_per_year: int = 252) -> pd.Series:
    """(252/21) x sum of squared daily log returns over the last ``window`` sessions."""
    lr = np.log(close).diff()
    return (lr ** 2).rolling(window, min_periods=window).sum() * (periods_per_year / window)


def variance_risk_premium(vix: pd.Series, close: pd.Series, window: int = 21) -> pd.Series:
    """VRP = (VIX/100)^2 - realised variance (both annualised variances)."""
    return (vix.reindex(close.index) / 100.0) ** 2 - realised_variance(close, window)


def credit_exposure(hy: pd.Series, ma_window: int = 126, low_exposure: float = 0.5) -> pd.Series:
    """1.0 when HY <= its ``ma_window``-session moving average, else ``low_exposure``."""
    ma = hy.rolling(ma_window, min_periods=ma_window).mean()
    expo = pd.Series(np.where(hy <= ma, 1.0, low_exposure), index=hy.index)
    return expo.where(hy.notna() & ma.notna())


@register_strategy("credit_timing")
class CreditTiming(BaseStrategy):
    default_universe = "spy"
    description = ("Daily: SPY 1.0 when the Baa-Treasury credit spread (FRED BAA10Y, lagged one session) "
                   "is at or below its 126-session moving average, else 0.5 SPY / 0.5 T-bills; trades on change.")
    reference = ("Gilchrist & Zakrajsek (2012) 'Credit Spreads and Business Cycle Fluctuations', AER; "
                 "Philippon (2009) 'The Bond Market's q', QJE")
    requires = ("credit_spread",)
    defaults = {"asset": "SPY", "ma_window": 126, "low_exposure": 0.5}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"credit_spread": _fake_hy(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        if p["asset"] not in panel.close.columns:
            raise ValueError(f"credit_timing needs {p['asset']} in the panel")
        # the provider already applies the one-session publication lag
        hy = pd.Series(inputs["credit_spread"], dtype=float).reindex(panel.close.index)
        expo = credit_exposure(hy, p["ma_window"], p["low_exposure"])
        sig = _on_change(expo)
        valid = expo.dropna()
        return StrategySignal(_single_asset_frame(panel, p["asset"], sig),
                              diagnostics={"pct_full": float((valid == 1.0).mean()) if len(valid) else 0.0,
                                           "n_switches": float((valid != valid.shift(1)).iloc[1:].sum())})


@register_strategy("vrp_timing")
class VRPTiming(BaseStrategy):
    default_universe = "spy"
    description = ("Monthly (first session): SPY 1.0 when VRP = (VIX/100)^2 - 21-day realised variance is above "
                   "its expanding median (>= 756 sessions), else 0.5 SPY / 0.5 T-bills.")
    reference = ("Bollerslev, Tauchen & Zhou (2009) 'Expected Stock Returns and Variance Risk Premia', RFS")
    requires = ("vix_term",)
    defaults = {"asset": "SPY", "rv_window": 21, "min_history": 756, "low_exposure": 0.5}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"vix_term": _fake_vix(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        if p["asset"] not in panel.close.columns:
            raise ValueError(f"vrp_timing needs {p['asset']} in the panel")
        close = panel.close[p["asset"]]
        vix = inputs["vix_term"]["vix"]
        vrp = variance_risk_premium(vix, close, p["rv_window"])
        med = vrp.expanding(min_periods=p["min_history"]).median()
        expo = pd.Series(np.where(vrp > med, 1.0, p["low_exposure"]), index=close.index)
        expo = expo.where(vrp.notna() & med.notna())
        mask = rebalance_mask(close.index, "M")
        monthly = expo.where(mask)
        m = monthly.dropna()
        return StrategySignal(_single_asset_frame(panel, p["asset"], monthly),
                              diagnostics={"pct_full": float((m == 1.0).mean()) if len(m) else 0.0,
                                           "n_switches": float((m != m.shift(1)).iloc[1:].sum())})
