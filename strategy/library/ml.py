"""Strategy wrapper around the walk-forward cross-sectional ML scores.

The model training lives in ``experiments/cross_sectional.py`` (the layer
allowed to use ``models/``). This class only turns scores into a book.
"""
from __future__ import annotations

from .base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask,
                   register_strategy, sparse_targets)


@register_strategy("ml_ranker")
class MLRanker(BaseStrategy):
    description = ("Gradient-boosted cross-sectional ranker on 18 price/volume features (momentum, "
                   "reversal, volatility, beta, 52w-high, liquidity), refit yearly walk-forward.")
    reference = "Gu, Kelly & Xiu (2020) 'Empirical Asset Pricing via Machine Learning', Review of Financial Studies"
    requires = ("ml_scores",)
    defaults = {"quantile": 0.1, "long_short": False}
    grid = {"quantile": [0.1, 0.2]}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        mask = rebalance_mask(panel.close.index, "M")
        return {"ml_scores": (panel.close / panel.close.shift(42) - 1).where(mask, axis=0)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "ml_scores" not in inputs:
            raise ValueError("ml_ranker needs inputs['ml_scores'] from experiments.cross_sectional")
        scores = inputs["ml_scores"]
        valid = eligible(panel) & scores.notna()
        w = quantile_weights(scores, valid, quantile=self.params["quantile"],
                             long_short=self.params["long_short"])
        mask = rebalance_mask(panel.close.index, "M") & (scores.notna().sum(axis=1) > 0)
        return StrategySignal(sparse_targets(w, mask))
