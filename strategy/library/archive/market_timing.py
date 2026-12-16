"""Archived strategies from ``strategy/library/market_timing.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v5 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

from ..market_timing import (  # noqa: F401
    BaseStrategy,
    StrategySignal,
    _single_asset_frame,
    pd,
    rebalance_mask,
    register_strategy,
)


@register_strategy("trend_sma")
class TrendSMA(BaseStrategy):
    archived = True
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


@register_strategy("overnight")
class Overnight(BaseStrategy):
    archived = True
    default_universe = "spy"
    description = "Hold SPY only overnight: buy at the close, sell at the next open, every day."
    reference = "Cliff, Cooper & Gulen (2008) 'Return Differences between Trading and Non-trading Hours'; Lou, Polk & Skouras (2019)"
    defaults = {"asset": "SPY"}

    def generate(self, panel, inputs=None) -> StrategySignal:
        w = pd.Series(1.0, index=panel.close.index).where(panel.close[self.params["asset"]].notna())
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w), session="co")
