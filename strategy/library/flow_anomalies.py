"""Price/volume "flow" anomalies (pre-registered suite v5, rows 1-3).

* ``volume_shock``: high-volume return premium (Gervais, Kaniel & Mingelgrin 2001)
* ``frog_in_pan``: continuous-information momentum (Da, Gurun & Warachka 2014)
* ``overnight_momentum(_ls)``: overnight-return persistence (Lou, Polk & Skouras 2019)

All scores at date t use data up to the close of t (opens up to t's open).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask,
                   register_strategy, sparse_targets)


def _no_spy(ok: pd.DataFrame) -> pd.DataFrame:
    if "SPY" in ok.columns:
        ok = ok.copy()
        ok["SPY"] = False
    return ok


@register_strategy("volume_shock")
class VolumeShock(BaseStrategy):
    description = ("Weekly: long the top decile of 5-day mean volume / median volume over the prior "
                   "63 sessions (high-volume return premium).")
    reference = ("Gervais, Kaniel & Mingelgrin (2001) 'The High-Volume Return Premium', "
                 "Journal of Finance")
    defaults = {"recent": 5, "base": 63, "quantile": 0.1}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        vol = panel.volume.where(panel.volume > 0)
        recent = vol.rolling(p["recent"], min_periods=p["recent"]).mean()
        base = vol.shift(p["recent"]).rolling(p["base"], min_periods=int(p["base"] * 0.8)).median()
        score = np.log(recent / base)
        valid = _no_spy(eligible(panel)) & score.notna() & np.isfinite(score)
        w = quantile_weights(score, valid, p["quantile"])
        mask = rebalance_mask(panel.close.index, "W")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float((w[mask] > 0).sum(axis=1).mean())})


@register_strategy("frog_in_pan")
class FrogInPan(BaseStrategy):
    description = ("Monthly: within the top momentum quintile (t-252..t-21), long the half with the "
                   "most continuous information (lowest information discreteness).")
    reference = ("Da, Gurun & Warachka (2014) 'Frog in the Pan: Continuous Information and Momentum', "
                 "Review of Financial Studies")
    defaults = {"lookback": 252, "skip": 21, "top": 0.2}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        close = panel.close
        r = panel.returns("cc")
        win = p["lookback"] - p["skip"]
        pret = close.shift(p["skip"]) / close.shift(p["lookback"]) - 1.0
        obs = r.notna().rolling(win, min_periods=win).sum().shift(p["skip"])
        pos = (r > 0).astype(float).where(r.notna()).rolling(win, min_periods=int(win * 0.9)).sum().shift(p["skip"])
        neg = (r < 0).astype(float).where(r.notna()).rolling(win, min_periods=int(win * 0.9)).sum().shift(p["skip"])
        info_d = np.sign(pret) * (neg - pos) / obs
        valid = _no_spy(eligible(panel)) & pret.notna() & info_d.notna()
        winners = pret.where(valid).rank(axis=1, pct=True) > 1.0 - p["top"]
        id_w = info_d.where(winners)
        smooth = id_w.le(id_w.median(axis=1), axis=0) & winners
        n = smooth.sum(axis=1)
        w = smooth.astype(float).div(n.where(n >= 5), axis=0).fillna(0.0)
        mask = rebalance_mask(close.index, "M")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float(n[mask].mean()) if mask.any() else 0.0})


class _OvernightMomentum(BaseStrategy):
    long_short = False
    defaults = {"lookback": 252, "skip": 21, "quantile": 0.1}
    grid: dict = {}
    reference = ("Lou, Polk & Skouras (2019) 'A Tug of War: Overnight Versus Intraday Expected Returns', "
                 "Journal of Financial Economics")

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        co = np.log(panel.open / panel.close.shift(1))
        co = co.where(np.isfinite(co))
        win = p["lookback"] - p["skip"]
        score = co.rolling(win, min_periods=int(win * 0.9)).sum().shift(p["skip"])
        valid = _no_spy(eligible(panel)) & score.notna()
        w = quantile_weights(score, valid, p["quantile"], long_short=self.long_short)
        mask = rebalance_mask(panel.close.index, "M")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_long_names": float((w[mask] > 0).sum(axis=1).mean())})


@register_strategy("overnight_momentum")
class OvernightMomentum(_OvernightMomentum):
    description = "Monthly: long the top decile of cumulative overnight returns (t-252..t-21)."


@register_strategy("overnight_momentum_ls")
class OvernightMomentumLS(_OvernightMomentum):
    long_short = True
    description = ("Monthly: long top / short bottom decile of cumulative overnight returns "
                   "(t-252..t-21), dollar neutral.")
