"""Archived strategy from ``strategy/library/lead_lag.py``: ``peer_momentum``
(suite v8, trial 184).

Its 2018+ holdout Sharpe was below 0.30 (rule in docs/research/FINDINGS.md
section 8). Kept registered so suite v8 stays reproducible; hidden from
``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask, register_strategy,
                    sparse_targets, without)


def peer_scores(returns: pd.DataFrame, ok: pd.Series, recent: pd.Series, n_peers: int = 10,
                min_obs: int = 200) -> pd.Series:
    """One date's peer score: for each ``ok`` name, the mean ``recent`` return of
    the ``n_peers`` other ``ok`` names most correlated with it over ``returns``
    (pairs need ``min_obs`` common observations). The name's own return is not
    used; NaN when fewer than ``n_peers`` peers qualify."""
    names = ok[ok].index
    out = pd.Series(np.nan, index=ok.index)
    if len(names) <= n_peers:
        return out
    corr = returns[names].corr(min_periods=min_obs).to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)                       # never your own peer
    rec = recent[names].to_numpy(dtype=float)
    corr[:, ~np.isfinite(rec)] = np.nan                  # a peer needs a recent return
    filled = np.where(np.isfinite(corr), corr, -np.inf)
    top = np.argsort(-filled, axis=1, kind="stable")[:, :n_peers]
    enough = np.isfinite(np.take_along_axis(filled, top, axis=1)).all(axis=1)
    score = rec[top].mean(axis=1)
    out[names] = np.where(enough, score, np.nan)
    return out


@register_strategy("peer_momentum")
class PeerMomentum(BaseStrategy):
    archived = True
    description = ("Monthly: score each stock by the mean 21-session return of its 10 most "
                   "return-correlated peers (252 sessions, own return excluded); long the top decile, "
                   "equal weight (pre-registered v8, trial 184).")
    reference = ("Cohen & Frazzini (2008) 'Economic Links and Predictable Returns', Journal of Finance; "
                 "Ali & Hirshleifer (2020) 'Shared Analyst Coverage: Unifying Momentum Spillover "
                 "Effects', Journal of Financial Economics")
    defaults = {"corr_window": 252, "min_obs": 200, "n_peers": 10, "recent": 21, "quantile": 0.1}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        r = panel.returns("cc")
        recent = panel.close / panel.close.shift(p["recent"]) - 1.0
        ok = without(eligible(panel))
        mask = rebalance_mask(panel.close.index, "M")
        score = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
        for t in r.index[mask.to_numpy()]:
            pos = r.index.get_loc(t)
            if pos + 1 < p["corr_window"]:
                continue
            window = r.iloc[pos + 1 - p["corr_window"]: pos + 1]
            score.loc[t] = peer_scores(window, ok.loc[t], recent.loc[t], p["n_peers"], p["min_obs"])
        valid = ok & score.notna()
        w = quantile_weights(score, valid, quantile=p["quantile"])
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float((w[mask] != 0).sum(axis=1).mean())})
