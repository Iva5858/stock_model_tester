"""Price and corporate-action anomalies (pre-registered suite v9, section E,
trials 205-207; ``docs/research/PREREGISTRATION_v9.md``).

* ``long_term_reversal``: long-term losers beat long-term winners (De Bondt &
  Thaler 1985). Monthly, long the top decile of -(return t-1260..t-252).
* ``bab``: betting against beta (Frazzini & Pedersen 2014). Monthly, rank-
  weighted long low-beta / short high-beta, each leg levered to beta 1, so
  the book is beta-neutral and its gross can exceed 2.
* ``split_drift``: drift for a year after a forward split (Ikenberry, Rankine
  & Stice 1996; Desai & Jain 1997). 5% slots, at most 20 names, SPY filler.

All signals at date t use closes up to t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (HEDGE, BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask,
                   register_strategy, sparse_targets, without)
from .event_premia import _event_book, _sessions_since_last, _synthetic_events, most_recent_slots


# ── 205 long_term_reversal ──────────────────────────────────────────────────

def long_term_score(close: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """-(return from t-lookback to t-skip): high = long-term loser."""
    return -(close.shift(skip) / close.shift(lookback) - 1.0)


@register_strategy("long_term_reversal")
class LongTermReversal(BaseStrategy):
    description = ("Monthly: long the top decile of -(return t-1260..t-252), the biggest long-term "
                   "losers, equal weight; needs 1260 sessions of history (pre-registered v9, trial 205).")
    reference = ("De Bondt & Thaler (1985) 'Does the Stock Market Overreact?', Journal of Finance")
    defaults = {"lookback": 1260, "skip": 252, "quantile": 0.1, "freq": "M"}
    grid: dict = {}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        score = long_term_score(panel.close, p["lookback"], p["skip"])
        valid = without(eligible(panel, min_history=p["lookback"])) & score.notna() & np.isfinite(score)
        w = quantile_weights(score, valid, p["quantile"])
        mask = rebalance_mask(panel.close.index, p["freq"])
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float((w[mask] > 0).sum(axis=1).mean())
                                           if mask.any() else 0.0})


# ── 206 bab ─────────────────────────────────────────────────────────────────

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


# ── 207 split_drift ─────────────────────────────────────────────────────────

@register_strategy("split_drift")
class SplitDrift(BaseStrategy):
    description = ("Long for 252 sessions after a split with ratio > 1, from the close after the "
                   "ex-date; 5% per name, at most 20 (most recent first), rest in SPY "
                   "(pre-registered v9, trial 207).")
    reference = ("Ikenberry, Rankine & Stice (1996) 'What Do Stock Splits Really Signal?', JFQA; "
                 "Desai & Jain (1997) 'Long-Run Common Stock Returns following Stock Splits and "
                 "Reverse Splits', Journal of Business")
    requires = ("splits",)
    defaults = {"min_ratio": 1.0, "hold": 252, "slot": 0.05, "max_names": 20}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        # a 'split' every 126 sessions per ticker: forward (2.0) when the close is
        # at or above its past-year median, reverse (0.5) otherwise
        ev = _synthetic_events(panel, period=126)
        up = panel.close >= panel.close.rolling(252, min_periods=1).median()
        ratio = pd.DataFrame(np.where(up, 2.0, 0.5), index=panel.close.index, columns=panel.close.columns)
        return {"splits": ratio.where(ev)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "splits" not in inputs:
            raise ValueError("split_drift needs inputs['splits'] from experiments.provider_splits")
        p = self.params
        ratio = inputs["splits"].reindex(index=panel.close.index, columns=panel.close.columns)
        hits = ratio.where(ratio > p["min_ratio"])
        k = _sessions_since_last(hits.notna())
        ok = without(eligible(panel))
        active = (k >= 0) & (k < p["hold"]) & ok
        picks = most_recent_slots(k, hits.ffill(), active, p["max_names"])
        w, n = _event_book(picks, max_weight=p["slot"])
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "n_events": float(hits.notna().sum().sum())})
