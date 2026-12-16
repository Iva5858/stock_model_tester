"""Slow information diffusion between linked firms (pre-registered suite v8,
trials 184-185, ``docs/research/PREREGISTRATION_v8.md``).

* ``peer_momentum``: a stock's "peers" are the 10 eligible members whose daily
  returns co-moved most with it over the last year; buy the stocks whose peers
  rose most over the last month (Cohen & Frazzini 2008; Ali & Hirshleifer 2020).
* ``size_lead_lag``: big firms price sector news first, small firms follow
  (Lo & MacKinlay 1990; Hou 2007). Buy a sector's small names when its big
  names just beat SPY.

Both use data up to the close of the rebalance date only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (HEDGE, BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask,
                   register_strategy, sparse_targets, without)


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


def sector_lead_lag_row(ok: pd.Series, dollar_vol: pd.Series, ret: pd.Series, spy_ret: float,
                        sectors: dict, top_sectors: int = 2) -> tuple[pd.Series, list[str]]:
    """One date's ``size_lead_lag`` book and the chosen sectors.

    Within each GICS sector, ``ok`` names with a dollar volume are split into
    thirds by dollar volume; signal = leaders' mean ``ret`` minus ``spy_ret``.
    The laggers of the ``top_sectors`` best sectors with a positive signal are
    held equal weight; with none, 100% SPY."""
    names = ok[ok & dollar_vol.notna() & ret.notna()].index
    labels = pd.Series({c: sectors.get(c, "Unknown") for c in names}, dtype=object)
    labels = labels[~labels.isin(["Index", "Unknown"])]
    signal, laggers = {}, {}
    for sec, cols in labels.groupby(labels).groups.items():
        pct = dollar_vol[list(cols)].rank(pct=True)
        lead, lag = pct.index[pct > 2 / 3], pct.index[pct <= 1 / 3]
        if len(lead) and len(lag):
            signal[sec] = float(ret[lead].mean()) - spy_ret
            laggers[sec] = list(lag)
    sig = pd.Series(signal, dtype=float)
    chosen = list(sig[sig > 0].sort_values(ascending=False, kind="stable").index[:top_sectors])
    row = pd.Series(0.0, index=ok.index)
    held = [c for s in chosen for c in laggers[s]]
    if held:
        row[held] = 1.0 / len(held)
    elif HEDGE in row.index:
        row[HEDGE] = 1.0
    return row, chosen


@register_strategy("size_lead_lag")
class SizeLeadLag(BaseStrategy):
    description = ("Weekly: in each GICS sector, if the top third by dollar volume beat SPY over 5 "
                   "sessions, buy the bottom third; hold the laggers of the 2 best such sectors, equal "
                   "weight, else SPY (pre-registered v8, trial 185).")
    reference = ("Lo & MacKinlay (1990) 'When Are Contrarian Profits Due to Stock Market Overreaction?', "
                 "RFS; Hou (2007) 'Industry Information Diffusion and the Lead-Lag Effect in Stock "
                 "Returns', Review of Financial Studies")
    defaults = {"size_window": 63, "ret_window": 5, "top_sectors": 2}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        c = panel.close
        dv = (c * panel.volume).rolling(p["size_window"], min_periods=p["size_window"]).median()
        ret = c / c.shift(p["ret_window"]) - 1.0
        ok = without(eligible(panel))
        mask = rebalance_mask(c.index, "W")
        targets = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        in_spy = []
        for t in c.index[mask.to_numpy()]:
            spy_ret = ret.at[t, HEDGE]
            if not np.isfinite(spy_ret):
                continue
            row, chosen = sector_lead_lag_row(ok.loc[t], dv.loc[t], ret.loc[t], float(spy_ret),
                                              panel.sectors, p["top_sectors"])
            targets.loc[t] = row
            in_spy.append(not chosen)
        return StrategySignal(targets, diagnostics={"pct_weeks_spy": float(np.mean(in_spy)) if in_spy else 0.0})
