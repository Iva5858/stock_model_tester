"""Price and corporate-action anomalies (pre-registered suite v9, section E,
trials 205-207; ``docs/research/PREREGISTRATION_v9.md``).

* ``long_term_reversal``: long-term losers beat long-term winners (De Bondt &
  Thaler 1985). Monthly, long the top decile of -(return t-1260..t-252).
* ``bab`` (trial 206) was archived after the holdout: ``archive/price_anomalies.py``.
* ``split_drift``: drift for a year after a forward split (Ikenberry, Rankine
  & Stice 1996; Desai & Jain 1997). 5% slots, at most 20 names, SPY filler.

All signals at date t use closes up to t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask, register_strategy,
                   sparse_targets, without)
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
