"""Archived strategies from ``strategy/library/cross_sectional.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v8 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask, register_strategy,
                    sparse_targets, without)
from ..cross_sectional import Momentum, ResidualMomentum, _book


def _held_returns(targets: pd.DataFrame, returns: pd.DataFrame, lag: int) -> pd.Series:
    """Approximate daily return of a target book (no drift, no costs).
    Used only to measure a strategy's own past risk; uses past data only."""
    held = targets.ffill().shift(1 + lag).fillna(0.0)
    return (held * returns.fillna(0.0)).sum(axis=1)


@register_strategy("high_52w")
class FiftyTwoWeekHigh(BaseStrategy):
    archived = True
    description = "Buy stocks trading closest to their 52-week high (anchoring / under-reaction)."
    reference = "George & Hwang (2004) 'The 52-Week High and Momentum Investing', J. of Finance"
    defaults = {"window": 252, "quantile": 0.1, "long_short": False, "freq": "M",
                "weighting": "equal", "sector_neutral": False}
    grid = {"window": [126, 252], "quantile": [0.1, 0.2]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        score = c / c.rolling(p["window"], min_periods=int(p["window"] * 0.9)).max()
        return _book(panel, score, p)


@register_strategy("st_reversal")
class ShortTermReversal(BaseStrategy):
    archived = True
    description = "Weekly sector-neutral reversal: buy last week's losers, short last week's winners."
    reference = "Lehmann (1990); Lo & MacKinlay (1990); Da, Liu & Schaumburg (2014)"
    defaults = {"lookback": 5, "quantile": 0.1, "long_short": True, "freq": "W",
                "weighting": "equal", "sector_neutral": True}
    grid = {"lookback": [3, 5, 10], "quantile": [0.1, 0.2]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        score = -(c / c.shift(p["lookback"]) - 1.0)
        return _book(panel, score, p)


@register_strategy("managed_momentum")
class ManagedMomentum(BaseStrategy):
    archived = True
    description = ("Long-short 12-1 momentum, scaled each month to a constant volatility using the strategy's "
                   "own trailing 6-month realised vol. Sidesteps momentum crashes (2009) that sink raw momentum.")
    reference = "Barroso & Santa-Clara (2015) 'Momentum Has Its Moments', J. of Financial Economics; Daniel & Moskowitz (2016)"
    defaults = {"lookback": 252, "skip": 21, "quantile": 0.1, "target_vol": 0.12,
                "vol_window": 126, "max_leverage": 2.0, "residual": True}
    grid = {"target_vol": [0.08, 0.12, 0.16], "quantile": [0.1, 0.2], "residual": [True, False]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        lag = int((inputs or {}).get("execution_lag", 1))
        base_cls = ResidualMomentum if p["residual"] else Momentum
        base = base_cls(lookback=p["lookback"], skip=p["skip"], quantile=p["quantile"],
                        long_short=True).generate(panel).targets
        r = panel.returns("cc")
        strat = _held_returns(base, r, lag)
        vol = strat.rolling(p["vol_window"], min_periods=p["vol_window"] // 2).std() * np.sqrt(252)
        scale = (p["target_vol"] / vol.where(vol > 0)).clip(upper=p["max_leverage"])
        targets = base.mul(scale, axis=0)
        targets = targets.where(scale.notna(), np.nan)
        return StrategySignal(targets, diagnostics={"avg_leverage": float(scale.mean())})


@register_strategy("sector_trend")
class SectorTrend(BaseStrategy):
    archived = True
    default_universe = "sector_etfs"
    description = ("Time-series momentum on each of the 9 sector ETFs: hold a sector (vol-scaled) only while its "
                   "12-month excess return is positive; otherwise T-bills. Survivorship-bias-free.")
    reference = "Moskowitz, Ooi & Pedersen (2012) 'Time Series Momentum', J. of Financial Economics"
    defaults = {"lookback": 252, "target_vol": 0.15, "vol_window": 63, "freq": "M", "max_weight": 0.25}
    grid = {"lookback": [126, 252], "target_vol": [0.10, 0.15, 0.20]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        rf = panel.rf_daily if panel.rf_daily is not None else pd.Series(0.0, index=c.index)
        rf_cum = (1 + rf).rolling(p["lookback"]).apply(np.prod, raw=True) - 1
        excess = (c / c.shift(p["lookback"]) - 1).sub(rf_cum, axis=0)
        on = (excess > 0) & panel.membership
        vol = panel.returns("cc").rolling(p["vol_window"], min_periods=p["vol_window"] // 2).std() * np.sqrt(252)
        n = panel.membership.sum(axis=1).clip(lower=1)
        # Each sector gets an equal share of the vol budget.
        w = (p["target_vol"] / vol).div(n, axis=0).clip(upper=p["max_weight"]).where(on, 0.0).fillna(0.0)
        total = w.sum(axis=1)
        w = w.div(total.clip(lower=1.0), axis=0)  # never lever the book
        mask = rebalance_mask(c.index, p["freq"]) & excess.notna().any(axis=1)
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_exposure": float(w[mask].sum(axis=1).mean())})


@register_strategy("max_lottery")
class MaxLottery(BaseStrategy):
    archived = True
    description = ("Monthly, dollar neutral (100% long, 100% short): long the bottom decile of MAX (largest "
                   "daily return over the last 21 sessions), short the top decile, equal weight "
                   "(pre-registered v8, trial 189).")
    reference = ("Bali, Cakici & Whitelaw (2011) 'Maxing Out: Stocks as Lotteries and the Cross-Section "
                 "of Expected Returns', Journal of Financial Economics")
    defaults = {"window": 21, "quantile": 0.1}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        mx = panel.returns("cc").rolling(p["window"], min_periods=p["window"]).max()
        valid = without(eligible(panel)) & mx.notna()
        # quantile_weights' long-short book is 0.5 / 0.5; the rule is 1.0 / 1.0
        w = 2.0 * quantile_weights(-mx, valid, quantile=p["quantile"], long_short=True)
        mask = rebalance_mask(panel.close.index, "M")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float((w[mask] != 0).sum(axis=1).mean())})
