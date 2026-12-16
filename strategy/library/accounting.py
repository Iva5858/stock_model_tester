"""Strategies on deeper 10-K accounting (pre-registration v9, section C,
trials 197–199, ``docs/research/PREREGISTRATION_v9.md``).

The signals are built in ``experiments/provider_fundamentals.py`` by the
``accounting`` provider (values usable from the first session after each
10-K's EDGAR filing date, dropped after 18 months); these classes only turn
them into monthly books. ``piotroski`` (trial 198) was archived after the
holdout: ``archive/accounting.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, hold_monthly, register_strategy, without
from .cross_sectional import _book


def _synthetic_accounting(panel) -> dict[str, pd.DataFrame]:
    """Offline stand-ins: slow, monthly-updated frames from past prices only."""
    c = panel.close
    base = {
        "cbop": c.shift(21) / c.shift(147),
        "rd_to_mcap": c.shift(63) / c - 0.85,          # a few <= 0, like firms without R&D
        "book_to_market": c.shift(126) / c,
        "fscore": np.floor((c.shift(42) / c).rank(axis=1, pct=True) * 9.0),
    }
    return {k: hold_monthly(v, c.index) for k, v in base.items()}


def _need(inputs, name: str) -> dict[str, pd.DataFrame]:
    if not inputs or "accounting" not in inputs:
        raise ValueError(f"{name} needs inputs['accounting'] from experiments.provider_fundamentals")
    return inputs["accounting"]


@register_strategy("cash_profitability")
class CashProfitability(BaseStrategy):
    description = ("Cash-based operating profitability, (operating income + R&D − ΔAR − Δinventory + "
                   "ΔAP) / assets from the latest 10-K; long the top decile, equal weight, monthly "
                   "(pre-registered v9, trial 197).")
    reference = ("Ball, Gerakos, Linnainmaa & Nikolaev (2016) 'Accruals, Cash Flows, and Operating "
                 "Profitability in the Cross Section of Stock Returns', JFE")
    default_universe = "sp500_pit"
    requires = ("accounting",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"accounting": _synthetic_accounting(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        acc = _need(inputs, self.name)
        idx, cols = panel.close.index, panel.close.columns
        valid = without(eligible(panel))
        score = acc["cbop"].reindex(index=idx, columns=cols)
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=valid)


@register_strategy("rd_intensity")
class RDIntensity(BaseStrategy):
    description = ("R&D expense (latest 10-K) / market cap among firms with R&D > 0; long the top "
                   "decile, equal weight, monthly (pre-registered v9, trial 199).")
    reference = ("Chan, Lakonishok & Sougiannis (2001) 'The Stock Market Valuation of Research and "
                 "Development Expenditures', JF")
    default_universe = "sp500_pit"
    requires = ("accounting",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"accounting": _synthetic_accounting(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        acc = _need(inputs, self.name)
        idx, cols = panel.close.index, panel.close.columns
        valid = without(eligible(panel))
        rd = acc["rd_to_mcap"].reindex(index=idx, columns=cols)
        return _book(panel, rd.where(rd > 0), {"quantile": self.params["quantile"], "long_short": False,
                                               "freq": "M"}, valid=valid)
