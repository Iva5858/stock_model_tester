"""Event-timing premia (pre-registered suite v5, rows 4-5; v8 trial 186).

* ``earnings_season``: earnings-announcement premium around the *expected*
  next announcement (Frazzini & Lamont 2007; Barber et al. 2013).
* ``dividend_increase``: drift after dividend increases (Michaely, Thaler &
  Womack 1995).

* ``friday_drift``: stronger drift after good earnings news released on a
  Friday, when investors are less attentive (DellaVigna & Pollet 2009).

The v5 books hold equal weights, each name <= 10%; ``friday_drift`` holds 5%
slots for up to 20 names. All park unfilled weight in SPY.

Also the shared hedged short event book (``hedged_slot_book``,
``_ShortAfterEvent``: -5% per name, each hedged with +5% SPY) of the v9 EDGAR
event strategies and v10 ``cfo_departure`` / ``comment_letter_short``.
Target rows are emitted only when the set of names changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import HEDGE, BaseStrategy, StrategySignal, eligible, register_strategy, without

MAX_WEIGHT = 0.10


def _event_book(picks: pd.DataFrame, max_weight: float = MAX_WEIGHT) -> tuple[pd.DataFrame, pd.Series]:
    """Equal weight over picked names, each <= ``max_weight``, rest in SPY; rows only on changes."""
    n = picks.sum(axis=1)
    per = (1.0 / n.where(n > 0)).clip(upper=max_weight).fillna(0.0)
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
        ok = without(eligible(panel))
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
        ok = without(eligible(panel))
        picks = (k >= 0) & (k < p["hold"]) & ok
        w, n = _event_book(picks)
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "n_events": float(events.sum().sum())})


FRIDAY = 4


def friday_events(ear: pd.DataFrame, min_ear: float, friday: bool = True) -> pd.DataFrame:
    """EARs (on the date they become known, d0+1) of events whose d0, the
    session before, is a Friday (``friday=False``: any other weekday) and whose
    EAR >= ``min_ear``; NaN elsewhere."""
    d0 = pd.Series(ear.index, index=ear.index).shift(1)
    on_friday = (d0.dt.day_of_week == FRIDAY).to_numpy()
    day_ok = on_friday if friday else (d0.notna().to_numpy() & ~on_friday)
    return ear.where((ear >= min_ear) & day_ok[:, None])


def most_recent_slots(k: pd.DataFrame, size: pd.DataFrame, active: pd.DataFrame,
                      max_names: int) -> pd.DataFrame:
    """Per row, keep at most ``max_names`` active names: the smallest
    ``k`` (most recent events), ties broken by the larger ``size``."""
    keep = active.to_numpy().copy()
    kk, ss = k.to_numpy(), size.to_numpy()
    for i in np.nonzero(keep.sum(axis=1) > max_names)[0]:
        cols = np.nonzero(keep[i])[0]
        order = np.lexsort((-ss[i, cols], kk[i, cols]))   # last key is primary
        keep[i] = False
        keep[i, cols[order[:max_names]]] = True
    return pd.DataFrame(keep, index=active.index, columns=active.columns)


@register_strategy("friday_drift")
class FridayDrift(BaseStrategy):
    description = ("Long for 60 sessions after earnings announced on a Friday (d0) with a 3-day "
                   "announcement return >= +2%; 5% per name, at most 20 (most recent first), rest in "
                   "SPY (pre-registered v8, trial 186).")
    reference = ("DellaVigna & Pollet (2009) 'Investor Inattention and Friday Earnings Announcements', "
                 "Journal of Finance")
    requires = ("earnings_ear",)
    #: ``friday=False`` is the pre-registered non-Friday diagnostic (not a trial)
    defaults = {"min_ear": 0.02, "hold": 60, "slot": 0.05, "max_names": 20, "friday": True}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        ev = _synthetic_events(panel, period=21)
        return {"earnings_ear": panel.returns("cc").rolling(3, min_periods=3).sum().where(ev)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "earnings_ear" not in inputs:
            raise ValueError("friday_drift needs inputs['earnings_ear'] from experiments.provider_earnings")
        p = self.params
        ear = inputs["earnings_ear"].reindex(index=panel.close.index, columns=panel.close.columns)
        hits = friday_events(ear, p["min_ear"], p["friday"])
        k = _sessions_since_last(hits.notna())
        last_ear = hits.ffill()
        ok = without(eligible(panel))
        active = (k >= 0) & (k < p["hold"]) & ok
        picks = most_recent_slots(k, last_ear, active, p["max_names"])
        w, n = _event_book(picks, max_weight=p["slot"])
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "n_events": float(hits.notna().sum().sum())})


# ── hedged short event books (v9 section A, v10 section C) ───────────────────

def hedged_slot_book(long: pd.DataFrame, short: pd.DataFrame, slot: float) -> pd.DataFrame:
    """+slot per long name, -slot per short name, SPY = -(sum of stock
    weights); rows only where the picks change (NaN = hold)."""
    w = long.astype(float) * slot - short.astype(float) * slot
    if HEDGE in w.columns:
        w[HEDGE] = 0.0
        w[HEDGE] = -w.sum(axis=1)
    picks = long.astype(int) - short.astype(int)
    changed = picks.ne(picks.shift(1)).any(axis=1)
    changed.iloc[0] = True
    w.loc[~changed] = np.nan
    return w


def _hold_events(events: pd.DataFrame, size: pd.DataFrame, ok: pd.DataFrame, hold: int,
                 max_names: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Names inside ``hold`` sessions of their latest event (the event
    session counts as 0), capped at ``max_names`` newest. Returns (picks, k)."""
    k = _sessions_since_last(events)
    active = (k >= 0) & (k < hold) & ok
    return most_recent_slots(k, size, active, max_names), k


class _ShortAfterEvent(BaseStrategy):
    """Short each name for ``hold`` sessions after its event, hedged with SPY
    (v9 ``restatement_short`` / ``late_filer_short``, v10 trials 214-215)."""
    input_name = ""
    provider_module = "experiments.provider_edgar_events"
    defaults = {"hold": 0, "slot": 0.05, "max_names": 20}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        ev = _synthetic_events(panel, period=150)
        return {cls.input_name: pd.DataFrame(1.0, index=panel.close.index,
                                             columns=panel.close.columns).where(ev)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or self.input_name not in inputs:
            raise ValueError(f"{self.name} needs inputs['{self.input_name}'] from "
                             f"{self.provider_module}")
        p = self.params
        ev = inputs[self.input_name].reindex(index=panel.close.index, columns=panel.close.columns)
        events = ev.notna()
        zeros = pd.DataFrame(0.0, index=events.index, columns=events.columns)
        picks, _ = _hold_events(events, zeros, without(eligible(panel)), p["hold"], p["max_names"])
        none = pd.DataFrame(False, index=picks.index, columns=picks.columns)
        w = hedged_slot_book(none, picks, p["slot"])
        n = picks.sum(axis=1)
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "pct_days_invested": float((n > 0).mean()),
                                              "n_events": float(events.sum().sum())})
