"""Opportunistic insider-purchase strategy (pre-registered v4, row 1).

The signal (count of opportunistic insiders buying in the last 3 months,
point-in-time) is built by the ``insider_buys`` provider in
``experiments/provider_insider.py``; this class only turns it into a book.
"""
from __future__ import annotations

import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy, sparse_targets

MAX_WEIGHT = 0.10
HEDGE = "SPY"


@register_strategy("insider_cluster")
class InsiderCluster(BaseStrategy):
    description = ("Monthly: equal-weight S&P 500 stocks where >= 1 opportunistic officer/director "
                   "bought on the open market (Form 4 code P, filed in the last 3 months; routine "
                   "insiders excluded); each name <= 10%, unfilled weight held in SPY.")
    reference = ("Cohen, Malloy & Pomorski (2012) 'Decoding Inside Information', Journal of Finance; "
                 "Lakonishok & Lee (2001) 'Are Insider Trades Informative?', Review of Financial Studies")
    requires = ("insider_buys",)
    defaults: dict = {}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        # synthetic stand-in built from past prices only: "insiders buy"
        # after a 63-session drawdown of more than 5%
        past = panel.close / panel.close.shift(63) - 1
        return {"insider_buys": (past < -0.05).astype(float).where(past.notna())}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "insider_buys" not in inputs:
            raise ValueError("insider_cluster needs inputs['insider_buys'] from experiments.provider_insider")
        sig = inputs["insider_buys"].reindex(index=panel.close.index, columns=panel.close.columns)
        ok = eligible(panel)
        if HEDGE in ok.columns:
            ok[HEDGE] = False
        picks = (sig >= 1) & ok
        n = picks.sum(axis=1)
        per_name = (1.0 / n.where(n > 0)).clip(upper=MAX_WEIGHT).fillna(0.0)
        w = picks.astype(float).mul(per_name, axis=0)
        if HEDGE in w.columns:
            w[HEDGE] = (1.0 - w.sum(axis=1)).clip(lower=0.0)
        mask = rebalance_mask(panel.close.index, "M")
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float(n[mask].mean()) if mask.any() else 0.0})
