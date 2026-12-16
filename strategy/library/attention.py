"""Web-attention strategy (pre-registration v10, section D, trial 217,
``docs/research/PREREGISTRATION_v10.md``).

The signal (abnormal Wikipedia pageviews, point in time) is built by the
``wiki_attention`` provider in ``experiments/provider_wiki.py``; this class
only turns it into a monthly long-only top-decile book.
"""
from __future__ import annotations

import numpy as np

from .base import BaseStrategy, StrategySignal, eligible, register_strategy, without
from .cross_sectional import _book


@register_strategy("wiki_attention")
class WikiAttention(BaseStrategy):
    description = ("Monthly: long the top decile of abnormal Wikipedia attention, ln(mean daily "
                   "pageviews, last 21 days) − ln(mean, the 126 days before), data through t−1; "
                   "equal weight (pre-registered v10, trial 217).")
    reference = ("Moat et al. (2013) 'Quantifying Wikipedia Usage Patterns Before Stock Market "
                 "Moves', Scientific Reports; Behrendt, Peter & Zimmermann (2020); Pyun (2025, SSRN)")
    default_universe = "sp500_pit"
    requires = ("wiki_attention",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        # synthetic stand-in from past volume only, same windows as the real
        # score and the same t-1 timing: log 21-day vs prior 126-day mean
        v = panel.volume.shift(1)
        s = v.rolling(21, min_periods=1).mean()
        lg = v.shift(21).rolling(126, min_periods=100).mean()
        return {"wiki_attention": np.log(s) - np.log(lg)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "wiki_attention" not in inputs:
            raise ValueError("wiki_attention needs inputs['wiki_attention'] from experiments.provider_wiki")
        idx, cols = panel.close.index, panel.close.columns
        score = inputs["wiki_attention"].reindex(index=idx, columns=cols)
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=without(eligible(panel)))
