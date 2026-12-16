"""``fomc_cycle`` (suite v10, trial 208; docs/research/PREREGISTRATION_v10.md, section A).
Archived after the v10 holdout (Sharpe below 0.30); kept registered so v10 reproduces.

SPY on sessions in even weeks of the FOMC cycle (weeks 0, 2, 4, 6, ... after a
scheduled announcement), T-bills in odd weeks. The schedule is known in
advance, so targets are planned a session ahead with ``earn_days`` like
``turn_of_month``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import StrategySignal, register_strategy
from ..event_calendar import _calendar, earn_days
from ..timing_v10 import _V10Timing


def fomc_cycle_week(sessions: pd.DatetimeIndex, announcements: pd.DatetimeIndex) -> pd.Series:
    """Cycle week w = floor((d + 1) / 5) for each session, where d is the number
    of sessions since the most recent announcement session (d = 0 on it).
    The session before an announcement has d = -1 relative to that
    announcement, so it is week 0 of the next cycle. NaN before the first
    announcement. An announcement on a non-session maps to the next session.
    """
    sessions = pd.DatetimeIndex(sessions)
    ann = pd.DatetimeIndex(announcements).sort_values()
    pos = np.unique(sessions.searchsorted(ann, side="left"))
    is_ann = np.zeros(len(sessions) + 1, dtype=bool)
    is_ann[pos[pos < len(sessions)]] = True
    i = np.arange(len(sessions))
    # latest announcement position <= i + 1 (the next session counts)
    last = np.where(is_ann[1:], i + 1, np.where(is_ann[:-1], i, -1))
    last = pd.Series(last, dtype=float).replace(-1, np.nan).ffill().to_numpy()
    d = i - last
    return pd.Series(np.floor((d + 1) / 5), index=sessions)


def fomc_cycle_exposure(index: pd.DatetimeIndex, announcements: pd.DatetimeIndex, lag: int) -> pd.Series:
    """1.0 if the session a target set at the close of each date earns on lies
    in an even cycle week, 0.0 if odd, NaN before the first announcement."""
    index = pd.DatetimeIndex(index)
    ann = pd.DatetimeIndex(announcements)
    start = min(index[0], ann.min()) if len(ann) else index[0]
    cal = _calendar(pd.DatetimeIndex([start, index[-1]]))
    week = fomc_cycle_week(cal, ann)
    w = week.reindex(earn_days(index, lag)).to_numpy()
    return pd.Series(np.where(np.isnan(w), np.nan, (w % 2 == 0).astype(float)), index=index)



@register_strategy("fomc_cycle")
class FOMCCycle(_V10Timing):
    archived = True
    description = ("Hold SPY in even weeks of the FOMC cycle (w = floor((d+1)/5), d = sessions since the latest "
                   "scheduled announcement; the session before one is week 0), T-bills in odd weeks; planned "
                   "a session ahead, trades on change (pre-registered v10, trial 208).")
    reference = ("Cieslak, Morse & Vissing-Jorgensen (2019) 'Stock Returns over the FOMC Cycle', "
                 "J. of Finance")
    requires = ("fomc_days",)
    defaults = {"asset": "SPY"}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        idx = panel.close.index
        return {"fomc_days": pd.bdate_range(idx[0], idx[-1] + pd.Timedelta(days=120), freq="33B")}

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        lag = int(inputs.get("execution_lag", 1))
        expo = fomc_cycle_exposure(panel.close.index, pd.DatetimeIndex(inputs["fomc_days"]), lag)
        valid = expo.dropna()
        return self._signal(panel, expo, pct_time_invested=float(valid.mean()) if len(valid) else 0.0)
