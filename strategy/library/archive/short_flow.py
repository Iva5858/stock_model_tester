"""Abnormal short-volume strategy (pre-registered v9, trial 196).

The signal (abnormal FINRA short-sale ratio, point in time) is built by the
``short_volume`` provider in ``experiments/provider_short_volume.py``; this
class only turns it into a market-neutral book: weekly, long the bottom
decile (least abnormal shorting) and short the top decile, equal weight,
50% long / 50% short.

Archived after suite v9: 2018+ holdout Sharpe below 0.30 (rule in docs/research/FINDINGS.md
section 8). Kept registered so suite v9 stays reproducible; hidden from ``alpha list``
unless ``--all``.
"""
from __future__ import annotations

from ..base import (BaseStrategy, StrategySignal, eligible, quantile_weights, rebalance_mask,
                    register_strategy, sparse_targets, without)


@register_strategy("short_volume")
class ShortVolume(BaseStrategy):
    archived = True
    description = ("Weekly market-neutral: long the bottom and short the top decile of the abnormal "
                   "FINRA short-sale ratio (5-day minus 63-day mean, through the prior day), equal "
                   "weight, 50/50.")
    reference = ("Diether, Lee & Werner (2009) 'Short-Sale Strategies and Return Predictability', RFS; "
                 "Boehmer, Jones & Zhang (2008) 'Which Shorts Are Informed?', Journal of Finance")
    requires = ("short_volume",)
    defaults = {"quantile": 0.1, "freq": "W"}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        # synthetic stand-in from past volume only: abnormal volume through
        # the prior session (5-day vs 63-day mean), like the real d+1 rule
        v = panel.volume.shift(1)
        return {"short_volume": v.rolling(5, min_periods=1).mean() / v.rolling(63, min_periods=40).mean() - 1}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "short_volume" not in inputs:
            raise ValueError("short_volume needs inputs['short_volume'] from experiments.provider_short_volume")
        p = self.params
        sig = inputs["short_volume"].reindex(index=panel.close.index, columns=panel.close.columns)
        valid = without(eligible(panel)) & sig.notna()
        # high abnormal shorting -> short; so rank on the negated score
        w = quantile_weights(-sig, valid, quantile=p["quantile"], long_short=True)
        mask = rebalance_mask(panel.close.index, p["freq"])
        return StrategySignal(sparse_targets(w, mask),
                              diagnostics={"avg_names": float((w[mask] != 0).sum(axis=1).mean())
                                           if mask.any() else 0.0})
