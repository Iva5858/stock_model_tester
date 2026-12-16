"""SEC EDGAR filing-metadata strategies (pre-registered suite v9, section A,
trials 192-195). All are market-neutral.

* ``restatement_short``  short 120 sessions after an 8-K item 4.02
  (Palmrose, Richardson & Scholz 2004; Hennes, Leone & Miller 2008).
* ``late_filer_short``   short 60 sessions after an NT 10-K / NT 10-Q
  (Alford, Jones & Zmijewski 1994; Bartov & Konchitchki 2017).
* ``earnings_delay``     short late reporters, long early ones
  (Johnson & So 2018; Bagnoli, Kross & Watts 2002).
* ``filing_size_change`` long 10-K "non-changers", short big changers
  (Cohen, Malloy & Nguyen 2020).

The event frames come from ``experiments/provider_edgar_events.py``. Event
books hold 5% slots, at most 20 names per leg (newest events kept, ties to
the larger signal), hedged with SPY = -(sum of stock weights); target rows
are written only when the book changes.

Archived after suite v9: 2018+ holdout Sharpe below 0.30 (rule in docs/research/FINDINGS.md
section 8). Kept registered so suite v9 stays reproducible; hidden from ``alpha list``
unless ``--all``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import HEDGE, BaseStrategy, StrategySignal, eligible, hold_monthly, register_strategy, without
from ..cross_sectional import _book
from ..event_premia import _sessions_since_last, _synthetic_events, most_recent_slots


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
    """Short each name for ``hold`` sessions after its event, hedged with SPY."""
    input_name = ""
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
                             "experiments.provider_edgar_events")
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


@register_strategy("restatement_short")
class RestatementShort(_ShortAfterEvent):
    archived = True
    description = ("Short for 120 sessions after an 8-K / 8-K/A with item 4.02 (non-reliance on "
                   "financial statements), -5% per name, at most 20, each hedged with +5% SPY "
                   "(pre-registered v9, trial 192).")
    reference = ("Palmrose, Richardson & Scholz (2004) 'Determinants of Market Reactions to Restatement "
                 "Announcements', JAE; Hennes, Leone & Miller (2008) 'The Importance of Distinguishing "
                 "Errors from Irregularities in Restatement Research', The Accounting Review")
    requires = ("edgar_restatements",)
    input_name = "edgar_restatements"
    defaults = {"hold": 120, "slot": 0.05, "max_names": 20}


@register_strategy("late_filer_short")
class LateFilerShort(_ShortAfterEvent):
    archived = True
    description = ("Short for 60 sessions after an NT 10-K or NT 10-Q (late-filing notice), -5% per "
                   "name, at most 20, each hedged with +5% SPY (pre-registered v9, trial 193).")
    reference = ("Alford, Jones & Zmijewski (1994) 'Extensions and Violations of the Statutory SEC Form "
                 "10-K Filing Requirements', JAE; Bartov & Konchitchki (2017) 'SEC Filings, Regulatory "
                 "Deadlines, and Capital Market Consequences', Accounting Horizons")
    requires = ("edgar_late_filings",)
    input_name = "edgar_late_filings"
    defaults = {"hold": 60, "slot": 0.05, "max_names": 20}


@register_strategy("earnings_delay")
class EarningsDelay(BaseStrategy):
    archived = True
    description = ("Short a stock once its earnings release (8-K 2.02) is 5 sessions past the expected "
                   "date (last year's same-quarter release + 364 days) until it reports or 40 sessions "
                   "pass; long 40 sessions after a release >= 5 days early; 5% slots, <= 20 names per "
                   "leg, SPY = -(sum of stock weights) (pre-registered v9, trial 194).")
    reference = ("Johnson & So (2018) 'Time Will Tell: Information in the Timing of Scheduled Earnings "
                 "News', JFQA; Bagnoli, Kross & Watts (2002) 'The Information in Management's Expected "
                 "Earnings Report Date: A Day Late, a Penny Short', JAR")
    requires = ("earnings_delay",)
    defaults = {"hold": 40, "slot": 0.05, "max_names": 20}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        report = _synthetic_events(panel, period=63)
        early = report & (panel.close / panel.close.shift(63) > 1.05)
        late = _synthetic_events(panel, period=126).shift(30, fill_value=False) & ~report
        one = pd.DataFrame(1.0, index=panel.close.index, columns=panel.close.columns)
        return {"earnings_delay": {"report": one.where(report), "early": (one * 6.0).where(early),
                                   "late": one.where(late)}}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "earnings_delay" not in inputs:
            raise ValueError("earnings_delay needs inputs['earnings_delay'] from "
                             "experiments.provider_edgar_events")
        p = self.params
        frames = {k: v.reindex(index=panel.close.index, columns=panel.close.columns)
                  for k, v in inputs["earnings_delay"].items()}
        ok = without(eligible(panel))
        early = frames["early"]
        longs, _ = _hold_events(early.notna(), early.ffill().fillna(0.0), ok, p["hold"], p["max_names"])
        # late: from the trigger session until the stock reports or ``hold`` sessions pass
        k_late = _sessions_since_last(frames["late"].notna())
        k_rep = _sessions_since_last(frames["report"].notna())
        not_reported = k_rep.isna() | (k_rep > k_late)
        active = (k_late >= 0) & (k_late < p["hold"]) & not_reported & ok
        zeros = pd.DataFrame(0.0, index=active.index, columns=active.columns)
        shorts = most_recent_slots(k_late, zeros, active, p["max_names"])
        w = hedged_slot_book(longs, shorts, p["slot"])
        return StrategySignal(w, diagnostics={"avg_long": float(longs.sum(axis=1).mean()),
                                              "avg_short": float(shorts.sum(axis=1).mean()),
                                              "n_early": float(early.notna().sum().sum()),
                                              "n_late": float(frames["late"].notna().sum().sum())})


@register_strategy("filing_size_change")
class FilingSizeChange(BaseStrategy):
    archived = True
    description = ("Monthly: long the bottom quintile and short the top quintile of |ln(10-K size / "
                   "previous 10-K size)| (valid 12 months from the filing session), equal weight, "
                   "50/50 (pre-registered v9, trial 195).")
    reference = "Cohen, Malloy & Nguyen (2020) 'Lazy Prices', Journal of Finance"
    requires = ("filing_size_change",)
    defaults = {"quantile": 0.2, "freq": "M"}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        c = panel.close
        return {"filing_size_change": hold_monthly(np.log(c / c.shift(252)).abs(), c.index)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "filing_size_change" not in inputs:
            raise ValueError("filing_size_change needs inputs['filing_size_change'] from "
                             "experiments.provider_edgar_events")
        change = inputs["filing_size_change"].reindex(index=panel.close.index, columns=panel.close.columns)
        # long = small change: quantile_weights goes long the highest score
        return _book(panel, -change, {"quantile": self.params["quantile"], "long_short": True,
                                      "freq": self.params["freq"]}, valid=without(eligible(panel)))
