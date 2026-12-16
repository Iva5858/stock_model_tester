"""Event-timing premia (pre-registered suite v5, rows 4-5).

* ``earnings_season``: earnings-announcement premium around the *expected*
  next announcement (Frazzini & Lamont 2007; Barber et al. 2013).
* ``dividend_increase``: drift after dividend increases (Michaely, Thaler &
  Womack 1995).

Both hold equal weights, each name <= 10%, and park unfilled weight in SPY.
Target rows are emitted only when the set of names changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, register_strategy

MAX_WEIGHT = 0.10
HEDGE = "SPY"


def _event_book(picks: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Equal weight over picked names, capped, rest in SPY; rows only on changes."""
    n = picks.sum(axis=1)
    per = (1.0 / n.where(n > 0)).clip(upper=MAX_WEIGHT).fillna(0.0)
    w = picks.astype(float).mul(per, axis=0)
    if HEDGE in w.columns:
        w[HEDGE] = (1.0 - w.sum(axis=1)).clip(lower=0.0)
    changed = picks.ne(picks.shift(1)).any(axis=1)
    changed.iloc[0] = True
    w.loc[~changed] = np.nan
    return w, n


def _sessions_since_last(event: pd.DataFrame) -> pd.DataFrame:
    """Per column: sessions since the most recent True at or before each row (NaN if none)."""
    pos = np.arange(len(event), dtype=float)[:, None] * np.ones((1, event.shape[1]))
    last = pd.DataFrame(np.where(event.to_numpy(), pos, np.nan), index=event.index,
                        columns=event.columns).ffill()
    return pd.DataFrame(pos, index=event.index, columns=event.columns) - last


def _synthetic_events(panel, period: int = 63) -> pd.DataFrame:
    """Offline stand-in: an 'event' every ``period`` sessions per ticker, phase by ticker."""
    idx = np.arange(len(panel.close.index))[:, None]
    phase = np.array([sum(map(ord, c)) % period for c in panel.close.columns])[None, :]
    return pd.DataFrame((idx % period) == phase, index=panel.close.index, columns=panel.close.columns)


@register_strategy("earnings_season")
class EarningsSeason(BaseStrategy):
    description = ("Daily: long stocks whose expected next earnings announcement (last 8-K 2.02 "
                   "event + 63 sessions) is within the next 5 sessions, through E+1; rest in SPY.")
    reference = ("Frazzini & Lamont (2007) 'The Earnings Announcement Premium and Trading Volume'; "
                 "Barber, De George, Lehavy & Trueman (2013) 'The Earnings Announcement Premium Around "
                 "the Globe', Journal of Financial Economics")
    requires = ("earnings_ear",)
    defaults = {"quarter": 63, "lead": 5, "after": 1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        ev = _synthetic_events(panel)
        return {"earnings_ear": panel.returns("cc").where(ev)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "earnings_ear" not in inputs:
            raise ValueError("earnings_season needs inputs['earnings_ear'] from experiments.provider_earnings")
        p = self.params
        ear = inputs["earnings_ear"].reindex(index=panel.close.index, columns=panel.close.columns)
        # the EAR is recorded on d0+1 (the session it becomes known), so d0 = known - 1
        k = _sessions_since_last(ear.notna())
        # expected E = d0 + quarter = known - 1 + quarter; hold while E-lead <= t <= E+after
        lo, hi = p["quarter"] - 1 - p["lead"], p["quarter"] - 1 + p["after"]
        ok = eligible(panel)
        if HEDGE in ok.columns:
            ok[HEDGE] = False
        picks = (k >= lo) & (k <= hi) & ok
        w, n = _event_book(picks)
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean())})


@register_strategy("dividend_increase")
class DividendIncrease(BaseStrategy):
    description = ("Long for 60 sessions after an ex-date whose dividend is >= 110% of the previous "
                   "one (paid 20-400 days earlier); equal weight, rest in SPY.")
    reference = ("Michaely, Thaler & Womack (1995) 'Price Reactions to Dividend Initiations and "
                 "Omissions: Overreaction or Drift?', Journal of Finance")
    requires = ("dividend_amounts",)
    defaults = {"min_ratio": 1.10, "min_gap_days": 20, "max_gap_days": 400, "hold": 60}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        ev = _synthetic_events(panel)
        amt = (panel.close.rolling(21, min_periods=1).mean() * 0.004).where(ev)
        return {"dividend_amounts": amt}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "dividend_amounts" not in inputs:
            raise ValueError("dividend_increase needs inputs['dividend_amounts'] from experiments.provider_market")
        p = self.params
        amounts = inputs["dividend_amounts"]
        events = pd.DataFrame(False, index=panel.close.index, columns=panel.close.columns)
        for col in amounts.columns.intersection(events.columns):
            s = amounts[col].dropna()
            s = s[s > 0]
            if len(s) < 2:
                continue
            prev_amt, prev_date = s.shift(1), pd.Series(s.index, index=s.index).shift(1)
            gap = (pd.Series(s.index, index=s.index) - prev_date).dt.days
            hit = (s >= p["min_ratio"] * prev_amt) & gap.between(p["min_gap_days"], p["max_gap_days"])
            dates = s.index[hit.to_numpy()]
            # an ex-date that is not a session maps to the next session
            pos = events.index.searchsorted(dates)
            pos = pos[pos < len(events.index)]
            events.iloc[pos, events.columns.get_loc(col)] = True
        k = _sessions_since_last(events)
        ok = eligible(panel)
        if HEDGE in ok.columns:
            ok[HEDGE] = False
        picks = (k >= 0) & (k < p["hold"]) & ok
        w, n = _event_book(picks)
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "n_events": float(events.sum().sum())})
