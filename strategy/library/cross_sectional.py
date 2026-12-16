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
                   sparse_targets, without)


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
    description = "Monthly: hold the least volatile quintile of stocks (trailing 1-year daily volatility), equal weight."
    reference = "Ang, Hodrick, Xing & Zhang (2006); Frazzini & Pedersen (2014) 'Betting Against Beta'"
    defaults = {"window": 252, "quantile": 0.2, "long_short": False, "freq": "M",
                "weighting": "equal", "sector_neutral": False}
    grid = {"window": [63, 126, 252], "quantile": [0.1, 0.2, 0.3]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        vol = panel.returns("cc").rolling(p["window"], min_periods=int(p["window"] * 0.8)).std()
        return _book(panel, -vol, p)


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


@register_strategy("momentum_state")
class MomentumState(BaseStrategy):
    description = ("Monthly: hold the registered momentum book (12-1, top decile) when SPY's 24-month "
                   "return is positive, otherwise the equal_weight book (pre-registered v8, trial 187).")
    reference = ("Cooper, Gutierrez & Hameed (2004) 'Market States and Momentum', Journal of Finance; "
                 "Daniel & Moskowitz (2016) 'Momentum Crashes', Journal of Financial Economics")
    defaults = {"state_window": 504}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        spy = panel.close["SPY"]
        state = spy / spy.shift(self.params["state_window"]) - 1.0
        up = state > 0                     # NaN (too little history) counts as "not up"
        mom = Momentum().generate(panel, inputs).targets
        ew = EqualWeight().generate(panel, inputs).targets
        targets = pd.DataFrame(np.where(up.to_numpy()[:, None], mom.to_numpy(), ew.to_numpy()),
                               index=mom.index, columns=mom.columns)
        mask = rebalance_mask(panel.close.index, "M")
        return StrategySignal(sparse_targets(targets.fillna(0.0), mask),
                              diagnostics={"pct_months_momentum": float(up[mask].mean())})


@register_strategy("max_lottery")
class MaxLottery(BaseStrategy):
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
