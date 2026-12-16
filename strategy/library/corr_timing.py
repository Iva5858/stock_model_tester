"""Average-correlation market timing (pre-registered suite v5, row 6).

Pollet & Wilson (2010): the average correlation between stocks is a priced
risk, so high average correlation predicts high market returns. The
strategy holds SPY at 1.0 when the 63-session average pairwise correlation
is above the median of its own history so far, else 0.5 SPY / 0.5 T-bills.

Average pairwise correlation from the equal-weight index variance:
    rho = (var_ew - mean(var_i) / N) / (mean(sd_i)^2 - mean(var_i) / N)
(exact if every pair had the same correlation; the standard shortcut).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (HEDGE, BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy,
                   sparse_targets)



def average_correlation(returns: pd.DataFrame, valid: pd.DataFrame, window: int = 63) -> pd.Series:
    r = returns.where(valid)
    ew = r.mean(axis=1)
    var_ew = ew.rolling(window, min_periods=int(window * 0.9)).var()
    var_i = r.rolling(window, min_periods=int(window * 0.9)).var().where(valid)
    n = var_i.notna().sum(axis=1)
    mean_var = var_i.mean(axis=1)
    mean_sd = np.sqrt(var_i).mean(axis=1)
    rho = (var_ew - mean_var / n) / (mean_sd ** 2 - mean_var / n)
    return rho.where(n >= 20)


@register_strategy("corr_timing")
class CorrTiming(BaseStrategy):
    description = ("Monthly: SPY 1.0 when the 63-day average pairwise stock correlation is above its "
                   "expanding median (>= 756 sessions), else 0.5 SPY / 0.5 T-bills.")
    reference = "Pollet & Wilson (2010) 'Average Correlation and Stock Market Returns', JFE"
    defaults = {"window": 63, "min_history": 756, "low_exposure": 0.5}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        if HEDGE not in panel.close.columns:
            raise ValueError("corr_timing needs SPY in the panel")
        ok = eligible(panel)
        ok[HEDGE] = False
        rho = average_correlation(panel.returns("cc"), ok, p["window"])
        med = rho.expanding(min_periods=p["min_history"]).median()
        expo = pd.Series(np.where(rho > med, 1.0, p["low_exposure"]), index=rho.index)
        expo[med.isna() | rho.isna()] = np.nan
        w = pd.DataFrame(0.0, index=panel.close.index, columns=panel.close.columns)
        w[HEDGE] = expo
        w = w[w[HEDGE].notna()].reindex(w.index)
        mask = rebalance_mask(panel.close.index, "M")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"pct_full": float((expo[mask] == 1.0).mean()) if mask.any() else 0.0})
