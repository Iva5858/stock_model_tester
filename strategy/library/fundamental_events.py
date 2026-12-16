"""Strategies on point-in-time SEC XBRL earnings and payout (pre-registered
rows 3 and 4 of ``docs/research/PREREGISTRATION_v6.md``).

The signals are built in ``experiments/provider_earnings_surprise.py``
(providers ``sue`` and ``net_payout``); these classes only turn them into
monthly, equal-weight top-decile books among eligible names.
"""
from __future__ import annotations

from .base import BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy
from .cross_sectional import _book


def _monthly(df, index):
    """Hold a frame's value fixed within each month (changes only at month starts)."""
    return df.where(rebalance_mask(index, "M"), axis=0).ffill()


@register_strategy("sue_drift")
class SUEDrift(BaseStrategy):
    description = ("Post-earnings-announcement drift: standardised unexpected earnings (seasonal "
                   "change in quarterly diluted EPS from SEC XBRL / std of the last 8 seasonal "
                   "changes), usable after the filing date, stale after 120 days; long the top "
                   "decile, equal weight, monthly.")
    reference = ("Bernard & Thomas (1989) 'Post-Earnings-Announcement Drift: Delayed Price Response "
                 "or Risk Premium?', JAR; Livnat & Mendenhall (2006) 'Comparing the Post-Earnings "
                 "Announcement Drift for Surprises Calculated from Analyst and Time Series "
                 "Forecasts', JAR")
    default_universe = "sp500_pit"
    requires = ("sue",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        c = panel.close
        surprise = (c / c.shift(63) - 1) / c.pct_change(fill_method=None).rolling(252, min_periods=126).std()
        return {"sue": _monthly(surprise, c.index)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "sue" not in inputs:
            raise ValueError("sue_drift needs inputs['sue'] from experiments.provider_earnings_surprise")
        valid = eligible(panel)
        score = inputs["sue"].reindex(index=valid.index, columns=valid.columns)
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=valid)


@register_strategy("payout_yield")
class PayoutYield(BaseStrategy):
    description = ("Net payout yield: (dividends + buybacks − share issuance) from the latest 10-K "
                   "cash-flow statement / market cap, usable after the filing date, stale after "
                   "18 months; long the top decile, equal weight, monthly.")
    reference = ("Boudoukh, Michaely, Richardson & Roberts (2007) 'On the Importance of Measuring "
                 "Payout Yield: Implications for Empirical Asset Pricing', Journal of Finance")
    default_universe = "sp500_pit"
    requires = ("net_payout",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        c = panel.close
        return {"net_payout": _monthly(c.shift(126) / c - 1, c.index)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "net_payout" not in inputs:
            raise ValueError("payout_yield needs inputs['net_payout'] from "
                             "experiments.provider_earnings_surprise")
        valid = eligible(panel)
        score = inputs["net_payout"].reindex(index=valid.index, columns=valid.columns)
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=valid)
