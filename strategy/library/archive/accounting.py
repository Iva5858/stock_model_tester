"""Archived strategy from ``strategy/library/accounting.py``: ``piotroski``
(suite v9, trial 198).

Its 2018+ holdout Sharpe was below 0.30 (rule in docs/research/FINDINGS.md
section 8). Kept registered so suite v9 stays reproducible; hidden from
``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import pandas as pd

from ..accounting import _need, _synthetic_accounting
from ..base import (HEDGE, BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy,
                    sparse_targets, without)


def piotroski_weights(bm: pd.DataFrame, fscore: pd.DataFrame, valid: pd.DataFrame, bm_top: float = 0.3,
                      min_score: float = 8, max_weight: float = 0.10) -> pd.DataFrame:
    """Equal weight (capped at ``max_weight``) on ``valid`` names in the top
    ``bm_top`` of book-to-market with F-score >= ``min_score``; the rest in SPY
    (cash if the panel has no SPY column)."""
    ok = valid & bm.notna()
    cheap = bm.where(ok).rank(axis=1, pct=True) > 1.0 - bm_top
    pick = cheap & (fscore >= min_score)
    n = pick.sum(axis=1)
    each = (1.0 / n.where(n > 0)).clip(upper=max_weight).fillna(0.0)
    w = pick.astype(float).mul(each, axis=0)
    if HEDGE in w.columns:
        w[HEDGE] = (1.0 - w.sum(axis=1)).clip(lower=0.0)
    return w


@register_strategy("piotroski")
class Piotroski(BaseStrategy):
    archived = True
    description = ("Among the cheapest 30% by book-to-market, hold stocks with Piotroski F-score >= 8, "
                   "equal weight capped at 10% a name, rest in SPY; monthly (pre-registered v9, "
                   "trial 198).")
    reference = ("Piotroski (2000) 'Value Investing: The Use of Historical Financial Statement "
                 "Information to Separate Winners from Losers', JAR")
    default_universe = "sp500_pit"
    requires = ("accounting",)
    defaults = {"bm_top": 0.3, "min_score": 8, "max_weight": 0.10}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"accounting": _synthetic_accounting(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        acc = _need(inputs, self.name)
        idx, cols = panel.close.index, panel.close.columns
        valid = without(eligible(panel))
        w = piotroski_weights(acc["book_to_market"].reindex(index=idx, columns=cols),
                              acc["fscore"].reindex(index=idx, columns=cols), valid,
                              self.params["bm_top"], self.params["min_score"], self.params["max_weight"])
        mask = rebalance_mask(idx, "M")
        names = (w.drop(columns=[HEDGE], errors="ignore") > 0).sum(axis=1)[mask]
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float(names.mean()) if len(names) else 0.0})
