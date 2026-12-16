"""Cross-sectional equity strategies on the S&P 500 universe.

Each ranks eligible stocks on a score built only from data up to the close
of the rebalance date, then holds an equal- or inverse-vol-weighted top
quantile (long-only) or top-minus-bottom quantile (long-short). See the
survivorship note in ``data/universe.py`` before trusting long-only numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (BaseStrategy, StrategySignal, demean_by_group, eligible, inverse_vol,
                   quantile_weights, rebalance_mask, register_strategy, rolling_beta,
                   sparse_targets)


def _book(panel, score: pd.DataFrame, p: dict, valid: pd.DataFrame | None = None) -> StrategySignal:
    valid = eligible(panel) if valid is None else valid
    valid = valid & score.notna()
    if p.get("sector_neutral"):
        score = demean_by_group(score.where(valid), panel.sectors)
    scale = inverse_vol(panel.returns("cc")) if p.get("weighting") == "inv_vol" else None
    w = quantile_weights(score, valid, quantile=p["quantile"], long_short=p["long_short"], scale=scale)
    mask = rebalance_mask(panel.close.index, p["freq"])
    return StrategySignal(sparse_targets(w, mask),
                          diagnostics={"avg_names": float((w[mask] != 0).sum(axis=1).mean())})


@register_strategy("equal_weight")
class EqualWeight(BaseStrategy):
    description = "Equal-weight every eligible S&P 500 member, rebalanced monthly (1/N)."
    reference = "DeMiguel, Garlappi & Uppal (2009) 'Optimal Versus Naive Diversification'"
    defaults = {"freq": "M"}

    def generate(self, panel, inputs=None) -> StrategySignal:
        valid = eligible(panel)
        w = valid.astype(float).div(valid.sum(axis=1).where(lambda s: s > 0), axis=0).fillna(0.0)
        return StrategySignal(sparse_targets(w, rebalance_mask(panel.close.index, self.params["freq"])))


@register_strategy("momentum")
class Momentum(BaseStrategy):
    description = "12-1 month price momentum: buy the past year's winners, skipping the latest month."
    reference = "Jegadeesh & Titman (1993) 'Returns to Buying Winners and Selling Losers', J. of Finance"
    defaults = {"lookback": 252, "skip": 21, "quantile": 0.1, "long_short": False,
                "freq": "M", "weighting": "equal", "sector_neutral": False}
    grid = {"lookback": [126, 189, 252], "skip": [0, 21], "quantile": [0.1, 0.2]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        score = c.shift(p["skip"]) / c.shift(p["lookback"]) - 1.0
        return _book(panel, score, p)


@register_strategy("residual_momentum")
class ResidualMomentum(BaseStrategy):
    description = ("Momentum in market-beta-hedged (idiosyncratic) returns, scaled by their volatility; "
                   "less exposed to momentum crashes than raw momentum.")
    reference = "Blitz, Huij & Martens (2011) 'Residual Momentum', J. of Empirical Finance"
    defaults = {"lookback": 252, "skip": 21, "beta_window": 252, "quantile": 0.1,
                "long_short": False, "freq": "M", "weighting": "equal", "sector_neutral": False}
    grid = {"lookback": [126, 252], "quantile": [0.1, 0.2]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        r = panel.returns("cc")
        mkt = r["SPY"] if "SPY" in r.columns else r.mean(axis=1)
        beta = rolling_beta(r, mkt, p["beta_window"]).shift(1)  # beta known before today
        resid = r - beta.mul(mkt, axis=0)
        win = p["lookback"] - p["skip"]
        lagged = resid.shift(p["skip"])
        mean = lagged.rolling(win, min_periods=int(win * 0.8)).mean()
        sd = lagged.rolling(win, min_periods=int(win * 0.8)).std()
        score = mean / sd.where(sd > 0)
        return _book(panel, score, p)


@register_strategy("low_vol")
class LowVolatility(BaseStrategy):
    description = "Hold the least volatile stocks (trailing 1-year daily volatility)."
    reference = "Ang, Hodrick, Xing & Zhang (2006); Frazzini & Pedersen (2014) 'Betting Against Beta'"
    defaults = {"window": 252, "quantile": 0.2, "long_short": False, "freq": "M",
                "weighting": "equal", "sector_neutral": False}
    grid = {"window": [63, 126, 252], "quantile": [0.1, 0.2, 0.3]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        vol = panel.returns("cc").rolling(p["window"], min_periods=int(p["window"] * 0.8)).std()
        return _book(panel, -vol, p)


@register_strategy("high_52w")
class FiftyTwoWeekHigh(BaseStrategy):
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


@register_strategy("momentum_lowvol")
class MomentumLowVol(BaseStrategy):
    description = ("Two-factor blend: average of cross-sectional ranks on 12-1 residual momentum and low "
                   "volatility. Momentum and low-vol returns are weakly correlated, so the blend diversifies.")
    reference = "Asness, Moskowitz & Pedersen (2013) 'Value and Momentum Everywhere' (multi-factor combination)"
    defaults = {"quantile": 0.1, "long_short": False, "freq": "M", "weighting": "equal",
                "sector_neutral": False, "mom_weight": 0.5}
    grid = {"quantile": [0.1, 0.2], "mom_weight": [0.3, 0.5, 0.7]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        valid = eligible(panel)
        rm = ResidualMomentum()
        r = panel.returns("cc")
        mkt = r["SPY"] if "SPY" in r.columns else r.mean(axis=1)
        beta = rolling_beta(r, mkt, 252).shift(1)
        resid = (r - beta.mul(mkt, axis=0)).shift(rm.params["skip"])
        win = rm.params["lookback"] - rm.params["skip"]
        mom = resid.rolling(win, min_periods=int(win * 0.8)).mean() / resid.rolling(
            win, min_periods=int(win * 0.8)).std()
        vol = r.rolling(252, min_periods=200).std()
        rk = lambda s: s.where(valid).rank(axis=1, pct=True)  # noqa: E731
        score = p["mom_weight"] * rk(mom) + (1 - p["mom_weight"]) * rk(-vol)
        return _book(panel, score, p, valid=valid)


@register_strategy("sector_momentum")
class SectorMomentum(BaseStrategy):
    default_universe = "sector_etfs"
    description = ("Hold the 3 S&P sector ETFs with the best 12-1 month return, monthly. "
                   "A survivorship-bias-free check on whether momentum is real.")
    reference = "Moskowitz & Grinblatt (1999) 'Do Industries Explain Momentum?', J. of Finance"
    defaults = {"lookback": 252, "skip": 21, "top_n": 3, "freq": "M"}
    grid = {"lookback": [126, 252], "top_n": [2, 3, 4]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        score = (c.shift(p["skip"]) / c.shift(p["lookback"]) - 1.0).where(panel.membership)
        rank = score.rank(axis=1, ascending=False)
        top = (rank <= p["top_n"]) & score.notna()
        w = top.astype(float).div(top.sum(axis=1).where(lambda s: s > 0), axis=0).fillna(0.0)
        return StrategySignal(sparse_targets(w, rebalance_mask(c.index, p["freq"]) & (top.sum(axis=1) > 0)))


def _held_returns(targets: pd.DataFrame, returns: pd.DataFrame, lag: int) -> pd.Series:
    """Approximate daily return of a target book (no drift, no costs).
    Used only to measure a strategy's own past risk; uses past data only."""
    held = targets.ffill().shift(1 + lag).fillna(0.0)
    return (held * returns.fillna(0.0)).sum(axis=1)


@register_strategy("managed_momentum")
class ManagedMomentum(BaseStrategy):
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
