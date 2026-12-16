"""Volatility-regime timing on SPY (suite v4, pre-registered rules)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, register_strategy
from .market_timing import TrendVol, VolTarget, _single_asset_frame


def _fake_vix(panel) -> pd.DataFrame:
    """Offline stand-in built from SPY's past realised vol (for tests only)."""
    r = panel.close["SPY"].pct_change(fill_method=None)
    vix = r.rolling(21, min_periods=10).std() * np.sqrt(252) * 100 * 1.2
    vix3m = r.rolling(63, min_periods=30).std() * np.sqrt(252) * 100 * 1.2
    return pd.DataFrame({"vix": vix, "vix3m": vix3m})


def _on_change(exposure: pd.Series) -> pd.Series:
    """Emit a target only when exposure changes."""
    e = exposure.copy()
    out = e.where(e != e.shift(1))
    first = e.first_valid_index()
    if first is not None:
        out.loc[first] = e.loc[first]
    return out


def panic_window(panel, vix: pd.Series, drawdown: float = 0.15, vix_level: float = 30.0,
                 window: int = 63) -> pd.Series:
    """True for the panic day and the following ``window - 1`` sessions."""
    close = panel.close["SPY"]
    high = close.rolling(252, min_periods=126).max()
    panic = (close <= (1 - drawdown) * high) & (vix.reindex(close.index) >= vix_level)
    # sessions since the most recent panic day (0 on a panic day)
    pos = pd.Series(np.arange(len(close)), index=close.index)
    last = pos.where(panic).ffill()
    since = pos - last
    return (since < window) & since.notna()


@register_strategy("vix_term")
class VixTermStructure(BaseStrategy):
    default_universe = "spy"
    description = ("Hold SPY while the VIX curve is in contango (5-day average of VIX/VIX3M below 1); "
                   "T-bills when it inverts.")
    reference = "Simon & Campasano (2014) 'The VIX Futures Basis'; Johnson (2017) 'Risk Premia and the VIX Term Structure', JFQA"
    requires = ("vix_term",)
    defaults = {"asset": "SPY", "avg_days": 5, "threshold": 1.0}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"vix_term": _fake_vix(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        v = inputs["vix_term"].reindex(panel.close.index)
        ratio = (v["vix"] / v["vix3m"]).rolling(p["avg_days"], min_periods=p["avg_days"]).mean()
        exposure = (ratio < p["threshold"]).astype(float).where(ratio.notna())
        return StrategySignal(_single_asset_frame(panel, p["asset"], _on_change(exposure)),
                              diagnostics={"pct_time_invested": float(exposure.mean())})


@register_strategy("panic_buyer")
class PanicBuyer(BaseStrategy):
    default_universe = "spy"
    description = ("SPY at 100%, raised to 150% (financed at T-bill + spread) for 63 sessions after a panic day: "
                   "SPY ≥ 15% below its 1-year high and VIX ≥ 30.")
    reference = "Nagel (2012) 'Evaporating Liquidity'; contrarian complement to time-series momentum"
    requires = ("vix_term",)
    defaults = {"asset": "SPY", "drawdown": 0.15, "vix_level": 30.0, "window": 63, "panic_exposure": 1.5}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"vix_term": _fake_vix(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        vix = inputs["vix_term"]["vix"]
        win = panic_window(panel, vix, p["drawdown"], p["vix_level"], p["window"])
        exposure = pd.Series(1.0, index=panel.close.index).where(~win, p["panic_exposure"])
        return StrategySignal(_single_asset_frame(panel, p["asset"], _on_change(exposure)),
                              diagnostics={"pct_time_levered": float(win.mean())})


@register_strategy("trend_vol_panic")
class TrendVolPanic(BaseStrategy):
    default_universe = "spy"
    description = "v3 trend_vol, but exposure is at least 100% during the 63 sessions after a panic day."
    reference = "trend_vol (Faber 2007; Moreira & Muir 2017) + panic override"
    requires = ("vix_term",)
    defaults = {"asset": "SPY", "drawdown": 0.15, "vix_level": 30.0, "window": 63}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"vix_term": _fake_vix(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        tv = TrendVol(asset=p["asset"])
        close = panel.close[p["asset"]]
        sma = close.rolling(tv.params["window"], min_periods=tv.params["window"]).mean()
        trend = (close > sma).astype(float).where(sma.notna())
        vt = VolTarget(asset=p["asset"], target_vol=tv.params["target_vol"], halflife=tv.params["halflife"],
                       max_leverage=tv.params["max_leverage"], band=tv.params["band"])
        raw = vt.exposure(panel) * trend
        win = panic_window(panel, inputs["vix_term"]["vix"], p["drawdown"], p["vix_level"], p["window"])
        raw = raw.where(~win, np.maximum(raw.fillna(0.0), 1.0))
        w = VolTarget._banded(raw, tv.params["band"])
        return StrategySignal(_single_asset_frame(panel, p["asset"], w),
                              diagnostics={"pct_time_panic": float(win.mean())})
