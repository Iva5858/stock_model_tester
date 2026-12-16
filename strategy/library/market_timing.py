"""Single-asset timing strategies on SPY.

These are free of survivorship bias (SPY has traded continuously since
1993) and of the cross-sectional data issues in a stock universe, which
makes them the most trustworthy results in the suite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday)
from pandas.tseries.offsets import CustomBusinessDay

from .base import BaseStrategy, StrategySignal, rebalance_mask, register_strategy, sparse_targets


def _single_asset_frame(panel, asset: str, weight: pd.Series) -> pd.DataFrame:
    if asset not in panel.close.columns:
        raise ValueError(f"Asset '{asset}' is not in the panel")
    out = pd.DataFrame(np.nan, index=panel.close.index, columns=panel.close.columns)
    out[asset] = weight
    other = [c for c in out.columns if c != asset]
    out.loc[weight.notna(), other] = 0.0
    return out


def _ewma_vol(returns: pd.Series, halflife: int) -> pd.Series:
    return np.sqrt((returns ** 2).ewm(halflife=halflife, min_periods=halflife).mean() * 252)


@register_strategy("buy_hold")
class BuyHold(BaseStrategy):
    default_universe = "spy"
    description = "Hold the asset 100%, rebalance never. The benchmark to beat."
    reference = "Passive benchmark"
    defaults = {"asset": "SPY"}

    def generate(self, panel, inputs=None) -> StrategySignal:
        close = panel.close[self.params["asset"]]
        w = pd.Series(np.nan, index=close.index)
        first = close.first_valid_index()
        w.loc[first] = 1.0
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w))


@register_strategy("trend_sma")
class TrendSMA(BaseStrategy):
    default_universe = "spy"
    description = "Long SPY when its close is above the N-day moving average, else T-bills; checked monthly."
    reference = "Faber (2007) 'A Quantitative Approach to Tactical Asset Allocation'; Moskowitz, Ooi & Pedersen (2012)"
    defaults = {"asset": "SPY", "window": 200, "freq": "M"}
    grid = {"window": [100, 150, 200, 250], "freq": ["W", "M"]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        close = panel.close[p["asset"]]
        sma = close.rolling(p["window"], min_periods=p["window"]).mean()
        w = (close > sma).astype(float).where(sma.notna())
        mask = rebalance_mask(close.index, p["freq"]) & sma.notna()
        w = w.where(mask)
        return StrategySignal(_single_asset_frame(panel, p["asset"], w),
                              diagnostics={"pct_time_invested": float((close > sma)[sma.notna()].mean())})


@register_strategy("vol_target")
class VolTarget(BaseStrategy):
    default_universe = "spy"
    description = "Scale SPY exposure to target a constant volatility (EWMA estimate); trade only when exposure moves more than a band."
    reference = "Moreira & Muir (2017) 'Volatility-Managed Portfolios', J. of Finance"
    defaults = {"asset": "SPY", "target_vol": 0.15, "halflife": 20, "max_leverage": 1.0, "band": 0.10}
    grid = {"target_vol": [0.10, 0.15, 0.20], "halflife": [10, 20, 40], "max_leverage": [1.0, 1.5]}

    @staticmethod
    def _banded(raw: pd.Series, band: float) -> pd.Series:
        """Emit a new target only when it differs from the last one by > band."""
        out = pd.Series(np.nan, index=raw.index)
        last = None
        for t, v in raw.items():
            if not np.isfinite(v):
                continue
            if last is None or abs(v - last) > band:
                out[t] = v
                last = v
        return out

    def exposure(self, panel) -> pd.Series:
        p = self.params
        r = panel.close[p["asset"]].pct_change(fill_method=None)
        vol = _ewma_vol(r, p["halflife"])
        return (p["target_vol"] / vol).clip(upper=p["max_leverage"])

    def generate(self, panel, inputs=None) -> StrategySignal:
        raw = self.exposure(panel)
        w = self._banded(raw, self.params["band"])
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w),
                              diagnostics={"avg_exposure": float(raw.mean())})


@register_strategy("trend_vol")
class TrendVol(BaseStrategy):
    default_universe = "spy"
    description = "Trend filter x volatility targeting: vol-scaled SPY exposure, cut to T-bills when below the moving average."
    reference = "Combination of Faber (2007) and Moreira & Muir (2017); see also Harvey et al. (2018) 'The Impact of Volatility Targeting'"
    defaults = {"asset": "SPY", "window": 200, "target_vol": 0.15, "halflife": 20,
                "max_leverage": 1.0, "band": 0.10}
    grid = {"window": [150, 200, 250], "target_vol": [0.10, 0.15, 0.20]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        close = panel.close[p["asset"]]
        sma = close.rolling(p["window"], min_periods=p["window"]).mean()
        trend = (close > sma).astype(float).where(sma.notna())
        vt = VolTarget(asset=p["asset"], target_vol=p["target_vol"], halflife=p["halflife"],
                       max_leverage=p["max_leverage"], band=p["band"])
        raw = (vt.exposure(panel) * trend)
        w = VolTarget._banded(raw, p["band"])
        return StrategySignal(_single_asset_frame(panel, p["asset"], w),
                              diagnostics={"avg_exposure": float(raw.mean())})


class NYSECalendar(AbstractHolidayCalendar):
    """Regular NYSE full-day holidays (one-off closures such as 9/11 or
    national days of mourning are not modelled)."""
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("USIndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@register_strategy("turn_of_month")
class TurnOfMonth(BaseStrategy):
    default_universe = "spy"
    description = "Hold SPY only from the last trading day of each month through the first 3 trading days of the next; T-bills otherwise."
    reference = "Ariel (1987); Lakonishok & Smidt (1988); McConnell & Xu (2008) 'Equity Returns at the Turn of the Month'"
    defaults = {"asset": "SPY", "days_before": 1, "days_after": 3}
    grid = {"days_before": [1, 2, 3], "days_after": [2, 3, 4]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        lag = int((inputs or {}).get("execution_lag", 1))
        idx = panel.close.index
        # The calendar is known in advance, so planning ahead is not look-ahead:
        # we use an exchange-holiday calendar, never future rows of the panel.
        cal = pd.date_range(idx[0] - pd.Timedelta(days=10), idx[-1] + pd.Timedelta(days=60),
                            freq=CustomBusinessDay(calendar=NYSECalendar()))
        cal_s = pd.Series(cal, index=cal)
        month = cal_s.dt.month + 100 * cal_s.dt.year
        pos_in_month = month.groupby(month).cumcount()
        from_end = month.groupby(month).cumcount(ascending=False)
        in_window = (pos_in_month < p["days_after"]) | (from_end < p["days_before"])
        # A target set at the close of t is traded at t+lag and earns on the
        # next trading day, t+lag+1.
        pos = cal.searchsorted(idx)
        earn_day = np.clip(pos + lag + 1, 0, len(cal) - 1)
        w = pd.Series(in_window.to_numpy()[earn_day].astype(float), index=idx)
        w = w.where(w != w.shift(1))  # trade only when the state changes
        w.iloc[0] = float(in_window.to_numpy()[earn_day[0]])
        return StrategySignal(_single_asset_frame(panel, p["asset"], w),
                              diagnostics={"pct_time_invested": float(in_window.mean())})


@register_strategy("overnight")
class Overnight(BaseStrategy):
    default_universe = "spy"
    description = "Hold SPY only overnight: buy at the close, sell at the next open, every day."
    reference = "Cliff, Cooper & Gulen (2008) 'Return Differences between Trading and Non-trading Hours'; Lou, Polk & Skouras (2019)"
    defaults = {"asset": "SPY"}

    def generate(self, panel, inputs=None) -> StrategySignal:
        w = pd.Series(1.0, index=panel.close.index).where(panel.close[self.params["asset"]].notna())
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w), session="co")
