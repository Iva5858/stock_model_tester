"""Archived strategy from ``strategy/library/price_anomalies.py``: ``bab``
(suite v9, trial 206).

Its 2018+ holdout Sharpe was below 0.30 (rule in docs/research/FINDINGS.md
section 8). Kept registered so suite v9 stays reproducible; hidden from
``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import (HEDGE, BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy,
                    sparse_targets, without)


def fp_beta(close: pd.DataFrame, market: pd.Series, corr_window: int = 756, corr_min: int = 500,
            vol_window: int = 252, vol_min: int = 240, shrink: float = 0.6,
            prior: float = 1.0) -> pd.DataFrame:
    """Frazzini-Pedersen beta: rho x sigma_i / sigma_m, shrunk to ``prior``.

    rho: correlation of overlapping 3-day log returns with the market over
    ``corr_window`` sessions (at least ``corr_min``); sigma: daily log-return
    volatility over ``vol_window`` sessions (at least ``vol_min``).
    """
    lr = np.log(close / close.shift(1))
    lm = np.log(market / market.shift(1))
    r3, m3 = lr.rolling(3, min_periods=3).sum(), lm.rolling(3, min_periods=3).sum()
    rho = r3.rolling(corr_window, min_periods=corr_min).corr(m3)
    sig = lr.rolling(vol_window, min_periods=vol_min).std()
    sig_m = lm.rolling(vol_window, min_periods=vol_min).std()
    beta = rho * sig.div(sig_m, axis=0)
    return shrink * beta + (1.0 - shrink) * prior


def bab_weights(beta: pd.DataFrame, valid: pd.DataFrame, min_names: int = 20
                ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Rank-weighted legs, each summing to 1, then levered to beta 1.

    Returns (weights, beta_L, beta_H): long = w_L / beta_L, short = -w_H / beta_H.
    """
    b = beta.where(valid)
    z = b.rank(axis=1)
    dist = z.sub(z.mean(axis=1), axis=0)          # mean rank = median rank
    w_h, w_l = dist.clip(lower=0), (-dist).clip(lower=0)
    w_h = w_h.div(w_h.sum(axis=1).where(lambda s: s > 0), axis=0)
    w_l = w_l.div(w_l.sum(axis=1).where(lambda s: s > 0), axis=0)
    beta_h, beta_l = (w_h * b).sum(axis=1, min_count=1), (w_l * b).sum(axis=1, min_count=1)
    ok = (b.notna().sum(axis=1) >= min_names) & (beta_l > 0) & (beta_h > 0)
    w = w_l.div(beta_l, axis=0).fillna(0.0) - w_h.div(beta_h, axis=0).fillna(0.0)
    w.loc[~ok] = 0.0
    return w, beta_l.where(ok), beta_h.where(ok)


@register_strategy("bab")
class BettingAgainstBeta(BaseStrategy):
    archived = True
    description = ("Monthly, market-neutral: rank-weighted long low-beta / short high-beta "
                   "(Frazzini-Pedersen beta, shrunk 0.6b+0.4), each leg levered to beta 1; gross "
                   "can exceed 2 (pre-registered v9, trial 206).")
    reference = ("Frazzini & Pedersen (2014) 'Betting Against Beta', Journal of Financial Economics")
    defaults = {"corr_window": 756, "corr_min": 500, "vol_window": 252, "vol_min": 240,
                "shrink": 0.6, "min_names": 20, "freq": "M"}
    grid: dict = {}
    #: the beta-neutral book is levered by 1/beta_L + 1/beta_H (about 2-2.5 in
    #: practice), so the generic 200% gross sanity bound does not apply
    max_gross = 4.0

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        if HEDGE not in panel.close.columns:
            raise ValueError("bab needs SPY in the panel as the market")
        beta = fp_beta(panel.close, panel.close[HEDGE], p["corr_window"], p["corr_min"],
                       p["vol_window"], p["vol_min"], p["shrink"])
        valid = without(eligible(panel)) & beta.notna()
        w, beta_l, beta_h = bab_weights(beta, valid, p["min_names"])
        mask = rebalance_mask(panel.close.index, p["freq"])
        live = mask & beta_l.notna()
        gross = w.abs().sum(axis=1)
        return StrategySignal(sparse_targets(w, mask), diagnostics={
            "avg_names": float((w[live] != 0).sum(axis=1).mean()) if live.any() else 0.0,
            "avg_gross": float(gross[live].mean()) if live.any() else 0.0,
            "max_gross": float(gross[live].max()) if live.any() else 0.0,
            "avg_beta_long": float(beta_l[live].mean()) if live.any() else float("nan"),
            "avg_beta_short": float(beta_h[live].mean()) if live.any() else float("nan")})
