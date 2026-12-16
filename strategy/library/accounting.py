"""Strategies on deeper 10-K accounting (pre-registration v9, section C,
trials 197–199, ``docs/research/PREREGISTRATION_v9.md``, and v10, section B,
trials 210–213, ``docs/research/PREREGISTRATION_v10.md``).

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
        "gp_to_assets": c.shift(42) / c.shift(189),
        "asset_growth": c.shift(21) / c.shift(273) - 1.0,
        "accruals": c.shift(84) / c.shift(21) - 1.0,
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


class _AccountingDecile(BaseStrategy):
    """Monthly equal-weight long book on one ``accounting`` frame: the top
    ``quantile`` of the frame, or the bottom one when ``lowest`` is set."""
    frame: str = ""
    lowest: bool = False
    default_universe = "sp500_pit"
    requires = ("accounting",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"accounting": _synthetic_accounting(panel)}

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        return -frame if self.lowest else frame

    def generate(self, panel, inputs=None) -> StrategySignal:
        acc = _need(inputs, self.name)
        idx, cols = panel.close.index, panel.close.columns
        valid = without(eligible(panel))
        score = self.score(acc[self.frame].reindex(index=idx, columns=cols))
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=valid)


@register_strategy("rd_broad")
class RDBroad(_AccountingDecile):
    description = ("R&D expense (latest 10-K) / market cap among firms with R&D > 0; long the top "
                   "quintile, equal weight, monthly (pre-registered v10, trial 210: robustness of "
                   "rd_intensity).")
    reference = ("Chan, Lakonishok & Sougiannis (2001) 'The Stock Market Valuation of Research and "
                 "Development Expenditures', JF")
    frame = "rd_to_mcap"
    defaults = {"quantile": 0.2}

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.where(frame > 0)


@register_strategy("gross_profitability")
class GrossProfitability(_AccountingDecile):
    description = ("Gross profit / total assets from the latest 10-K (gross profit = GrossProfit, else "
                   "revenue − cost of revenue); long the top decile, equal weight, monthly "
                   "(pre-registered v10, trial 211).")
    reference = "Novy-Marx (2013) 'The Other Side of Value: The Gross Profitability Premium', JFE"
    frame = "gp_to_assets"


@register_strategy("asset_growth")
class AssetGrowth(_AccountingDecile):
    description = ("Total assets (latest 10-K) / total assets (previous fiscal year's 10-K) − 1; long "
                   "the bottom decile (lowest growth), equal weight, monthly (pre-registered v10, "
                   "trial 212).")
    reference = ("Cooper, Gulen & Schill (2008) 'Asset Growth and the Cross-Section of Stock Returns', "
                 "JF")
    frame = "asset_growth"
    lowest = True


@register_strategy("low_accruals")
class LowAccruals(_AccountingDecile):
    description = ("Accruals = (net income − operating cash flow) / total assets, all from the latest "
                   "10-K; long the bottom decile (lowest accruals), equal weight, monthly "
                   "(pre-registered v10, trial 213).")
    reference = ("Sloan (1996) 'Do Stock Prices Fully Reflect Information in Accruals and Cash Flows "
                 "about Future Earnings?', TAR; Hribar & Collins (2002), JAR")
    frame = "accruals"
    lowest = True
