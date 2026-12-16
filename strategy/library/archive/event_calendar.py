"""Archived strategies from ``strategy/library/event_calendar.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v5 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import pandas as pd

from ..base import BaseStrategy, StrategySignal, register_strategy
from ..event_calendar import DividendMonth, Seasonality, earn_days
from ..market_timing import _single_asset_frame


@register_strategy("fomc_drift")
class FOMCDrift(BaseStrategy):
    archived = True
    default_universe = "spy"
    description = "Hold SPY only on scheduled FOMC announcement days (close before → close of the day); T-bills otherwise."
    reference = "Lucca & Moench (2015) 'The Pre-FOMC Announcement Drift', J. of Finance"
    requires = ("fomc_days",)
    defaults = {"asset": "SPY"}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        idx = panel.close.index
        return {"fomc_days": pd.bdate_range(idx[0], idx[-1] + pd.Timedelta(days=120), freq="33B")}

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        lag = int(inputs.get("execution_lag", 1))
        days = pd.DatetimeIndex(inputs["fomc_days"])
        idx = panel.close.index
        hold = pd.Series(earn_days(idx, lag).isin(days).astype(float), index=idx)
        w = hold.where(hold != hold.shift(1))
        w.iloc[0] = hold.iloc[0]
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w),
                              diagnostics={"days_invested_per_year": float(hold.mean() * 252)})


@register_strategy("seasonality_ls")
class SeasonalityLS(Seasonality):
    archived = True
    description = "Seasonality, long top decile and short bottom decile; dollar neutral."
    defaults = {"years": 20, "min_years": 5, "quantile": 0.1, "long_short": True}


@register_strategy("dividend_month_ls")
class DividendMonthLS(DividendMonth):
    archived = True
    description = "Long predicted dividend payers this month, short payers not predicted to pay; dollar neutral."
    defaults = {"long_short": True}
