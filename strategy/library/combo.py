"""Fixed-weight combination of registered strategies, as one book.

Used to paper-trade several strategies in one broker account: positions in
the same name (e.g. SPY from two components) net automatically. Each
component's targets are held between its own rebalances; a combined row is
emitted whenever any component rebalances, so a component that did not
rebalance that day is reset from its drifted weights to its last target
(slightly more turnover than running the books separately).

Weights are fixed in advance (no optimisation on returns). Components must
be close-to-close strategies.
"""
from __future__ import annotations

import pandas as pd

from .base import BaseStrategy, StrategySignal, get_strategy, register_strategy

NEAR_MISS = [["dividend_increase", 1 / 3], ["corr_timing", 1 / 3], ["trend_vol_panic", 1 / 3]]


@register_strategy("combo")
class Combo(BaseStrategy):
    description = ("Fixed-weight blend of registered strategies in one book (default: the v4/v5 "
                   "near-misses dividend_increase, corr_timing, trend_vol_panic, 1/3 each).")
    reference = "Forecast/strategy combination (Timmermann 2006; rpaper_1)"
    defaults = {"components": NEAR_MISS, "component_params": {}}
    grid: dict = {}

    def __init__(self, **params):
        super().__init__(**params)
        comps = self.params["components"]
        total = sum(float(w) for _, w in comps)
        if not comps or abs(total - 1.0) > 1e-6:
            raise ValueError(f"combo weights must sum to 1 (got {total})")
        self.parts = [(get_strategy(n)(**self.params["component_params"].get(n, {})), float(w))
                      for n, w in comps]
        # instance-level union of the inputs every component needs
        self.requires = tuple(dict.fromkeys(r for s, _ in self.parts for r in s.requires))

    @classmethod
    def example_inputs(cls, panel) -> dict:
        out = {}
        for n, _ in cls.defaults["components"]:
            out.update(get_strategy(n).example_inputs(panel))
        return out

    def label(self) -> str:
        return "combo[" + "+".join(f"{s.name}:{w:.2f}" for s, w in self.parts) + "]"

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        total = pd.DataFrame(0.0, index=panel.close.index, columns=panel.close.columns)
        any_row = pd.Series(False, index=panel.close.index)
        started = pd.Series(True, index=panel.close.index)
        diag = {}
        for strat, w in self.parts:
            sig = strat.generate(panel, inputs)
            if sig.session != "cc":
                raise ValueError(f"combo component {strat.name} is not close-to-close")
            t = sig.targets.reindex(index=total.index, columns=total.columns)
            rows = t.notna().any(axis=1)
            held = t.where(rows, None).ffill()
            started &= held.notna().any(axis=1)          # every component must have a target
            total = total.add(held.fillna(0.0) * w, fill_value=0.0)
            any_row |= rows
            diag[f"{strat.name}_rebalances"] = float(rows.sum())
        out = total.where(any_row & started)
        return StrategySignal(out, diagnostics=diag)
