"""Slow information diffusion between linked firms (pre-registered suite v8,
trial 185, ``docs/research/PREREGISTRATION_v8.md``; its sibling
``peer_momentum``, trial 184, is archived).

``size_lead_lag``: big firms price sector news first, small firms follow
(Lo & MacKinlay 1990; Hou 2007). Buy a sector's small names when its big
names just beat SPY. Uses data up to the close of the rebalance date only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import HEDGE, BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy, without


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
