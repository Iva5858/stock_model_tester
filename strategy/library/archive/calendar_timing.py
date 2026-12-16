"""Archived SPY calendar timing from suite v8 (trials 190-191,
``docs/research/PREREGISTRATION_v8.md``). Both had a 2018+ holdout Sharpe
below 0.30 (rule in docs/research/FINDINGS.md section 8). Kept registered so
suite v8 stays reproducible; hidden from ``alpha list`` unless ``--all``.

* ``opex_week``: hold SPY only in the Monday-Friday week that contains the
  month's third Friday, option-expiration week (Stivers & Sun 2013).
* ``halloween``: hold SPY only from November through April, "sell in May and
  go away" (Bouman & Jacobsen 2002).

T-bills otherwise. Like ``turn_of_month``, the target is planned ahead with
``earn_days`` on the public NYSE holiday calendar, never future panel rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseStrategy, StrategySignal, register_strategy
from ..event_calendar import earn_days
from ..market_timing import _single_asset_frame


def in_opex_week(dates: pd.DatetimeIndex) -> np.ndarray:
    """True for dates in the Monday-Friday calendar week holding their month's
    third Friday (whether or not that Friday is a session)."""
    first = dates.to_period("M").to_timestamp()
    third_friday = first + pd.to_timedelta((4 - first.day_of_week) % 7 + 14, unit="D")
    monday = third_friday - pd.Timedelta(days=4)
    d = dates.normalize()
    return np.asarray((d >= monday) & (d <= third_friday))


def in_halloween_season(dates: pd.DatetimeIndex) -> np.ndarray:
    """True for dates in November through April."""
    return np.asarray(dates.month.isin([11, 12, 1, 2, 3, 4]))


class _CalendarTiming(BaseStrategy):
    default_universe = "spy"
    defaults = {"asset": "SPY"}
    grid: dict = {}

    @staticmethod
    def window(dates: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError

    def generate(self, panel, inputs=None) -> StrategySignal:
        lag = int((inputs or {}).get("execution_lag", 1))
        idx = panel.close.index
        # a target set at the close of t earns on the session after t+lag
        invested = self.window(earn_days(idx, lag)).astype(float)
        w = pd.Series(invested, index=idx)
        w = w.where(w != w.shift(1))          # trade only when the state changes
        w.iloc[0] = invested[0]
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w),
                              diagnostics={"pct_time_invested": float(invested.mean())})


@register_strategy("opex_week")
class OpexWeek(_CalendarTiming):
    archived = True
    description = ("Hold SPY only on the sessions of the Monday-Friday week containing the month's third "
                   "Friday (monthly option expiration); T-bills otherwise (pre-registered v8, trial 190).")
    reference = ("Stivers & Sun (2013) 'Returns and Option Activity over the Option-Expiration Week for "
                 "S&P 100 Stocks', Journal of Banking & Finance")
    window = staticmethod(in_opex_week)


@register_strategy("halloween")
class Halloween(_CalendarTiming):
    archived = True
    description = ("Hold SPY from November through April, T-bills from May through October "
                   "(pre-registered v8, trial 191).")
    reference = ("Bouman & Jacobsen (2002) 'The Halloween Indicator, Sell in May and Go Away: Another "
                 "Puzzle', American Economic Review; Jacobsen & Zhang (2018)")
    window = staticmethod(in_halloween_season)
