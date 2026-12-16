"""SEC EDGAR event strategies of pre-registered suite v10, section C (trials 214-216).
Archived after the v10 holdout (Sharpe below 0.30); kept registered so v10 reproduces.

* ``cfo_departure``        short 60 sessions after an 8-K item 5.02 announcing a
  CFO departure, hedged with SPY (Mian 2001; Hennes, Leone & Miller 2008).
* ``comment_letter_short`` short 60 sessions after an SEC staff comment letter
  (``UPLOAD``) becomes public, hedged with SPY (Dechow, Lawrence & Ryans 2016;
  Cassell, Dreher & Myers 2013).
* ``earnings_premium``     long from 10 sessions before the expected earnings
  date until 1 session after the release (or 5 after the expected date if no
  release has come), 5% slots, SPY filler (Frazzini & Lamont 2007; Barber,
  De George, Lehavy & Trueman 2013).

The event frames come from ``experiments/provider_edgar_v10.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseStrategy, StrategySignal, eligible, register_strategy, without
from ..event_premia import _event_book, _ShortAfterEvent, _synthetic_events, most_recent_slots

# earnings_premium (pre-registered, trial 216); the expected date is the v9 ``earnings_delay`` one
PRIOR_MIN_DAYS, PRIOR_MAX_DAYS = 350, 380
YEAR_DAYS = 364


@register_strategy("cfo_departure")
class CfoDeparture(_ShortAfterEvent):
    archived = True
    description = ("Short for 60 sessions after an 8-K / 8-K/A with item 5.02 whose text puts "
                   "'chief/principal financial officer' within 200 characters of a departure stem "
                   "(resign, terminat, depart, step(ping) down, will leave, retire); -5% per name, at "
                   "most 20 (newest first), each hedged with +5% SPY (pre-registered v10, trial 214).")
    reference = ("Mian (2001) 'On the Choice and Replacement of Chief Financial Officers', JFE; "
                 "Hennes, Leone & Miller (2008) 'The Importance of Distinguishing Errors from "
                 "Irregularities in Restatement Research', The Accounting Review")
    requires = ("edgar_cfo_departures",)
    input_name = "edgar_cfo_departures"
    provider_module = "experiments.provider_edgar_v10"
    defaults = {"hold": 60, "slot": 0.05, "max_names": 20}


@register_strategy("comment_letter_short")
class CommentLetterShort(_ShortAfterEvent):
    archived = True
    description = ("Short for 60 sessions from the session after an SEC staff comment letter "
                   "(EDGAR UPLOAD) is filed, -5% per name, at most 20 (newest first), each hedged "
                   "with +5% SPY (pre-registered v10, trial 215).")
    reference = ("Dechow, Lawrence & Ryans (2016) 'SEC Comment Letters and Insider Sales', The "
                 "Accounting Review; Cassell, Dreher & Myers (2013) 'Reviewing the SEC's Review "
                 "Process: 10-K Comment Letters and the Cost of Remediation', The Accounting Review")
    requires = ("edgar_comment_letters",)
    input_name = "edgar_comment_letters"
    provider_module = "experiments.provider_edgar_v10"
    defaults = {"hold": 60, "slot": 0.05, "max_names": 20}


# ── earnings_premium ─────────────────────────────────────────────────────────

def _calendar(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The panel's sessions, extended by business days for expected dates past
    its end (only the last weeks of a panel depend on the extension)."""
    if len(index) == 0:
        return index
    ext = pd.bdate_range(index[-1] + pd.Timedelta(days=1), periods=400)
    return index.append(ext)


def prior_release(day: np.ndarray) -> np.ndarray:
    """For each release (sorted calendar days), the position of its prior-year
    same-quarter release: the one 350-380 days earlier closest to 364 days (-1 if none)."""
    out = np.full(len(day), -1)
    for i in range(len(day)):
        gap = day[i] - day[:i]
        cand = np.nonzero((gap >= PRIOR_MIN_DAYS) & (gap <= PRIOR_MAX_DAYS))[0]
        if len(cand):
            out[i] = cand[np.argmin(np.abs(gap[cand] - YEAR_DAYS))]
    return out


def premium_windows(pos: np.ndarray, index: pd.DatetimeIndex, lead: int, after: int,
                    wait: int) -> list[tuple[int, int, int]]:
    """Holding windows of one stock from its sorted release session positions:
    ``[(first, last, e), ...]`` in positions of ``_calendar(index)``, where e is
    the expected session (first session on or after release + 364 days).

    Hold from ``e - lead`` through the session ``after`` sessions after the
    actual release (the release whose prior-year release is this one), if that
    release comes by ``e + wait``; otherwise through ``e + wait``.
    """
    cal = _calendar(index)
    dates = index[pos]
    day = dates.values.astype("datetime64[D]").astype(np.int64)
    prior = prior_release(day)
    out = []
    for i in range(len(pos)):
        e = int(cal.searchsorted(dates[i] + pd.Timedelta(days=YEAR_DAYS), side="left"))
        nxt = np.nonzero(prior == i)[0]
        last = e + wait
        if len(nxt) and pos[nxt[0]] <= e + wait:
            last = int(pos[nxt[0]]) + after
        if last >= e - lead:
            out.append((e - lead, last, e))
    return out


def premium_distance(report: pd.DataFrame, lead: int, after: int, wait: int) -> pd.DataFrame:
    """Date x ticker: sessions between t and the expected date of a window
    holding the name on t (the smallest if several), NaN when not held."""
    index = report.index
    out = np.full(report.shape, np.inf)
    rows = np.arange(len(index))
    ev = report.notna().to_numpy()
    for j in range(report.shape[1]):
        pos = np.nonzero(ev[:, j])[0]
        for first, last, e in premium_windows(pos, index, lead, after, wait):
            lo, hi = max(first, 0), min(last, len(index) - 1)
            if lo > hi:
                continue
            out[lo:hi + 1, j] = np.minimum(out[lo:hi + 1, j], np.abs(rows[lo:hi + 1] - e))
    out[np.isinf(out)] = np.nan
    return pd.DataFrame(out, index=index, columns=report.columns)


@register_strategy("earnings_premium")
class EarningsPremium(BaseStrategy):
    archived = True
    description = ("Long from 10 sessions before the expected earnings date (last year's same-quarter "
                   "8-K 2.02 release + 364 days) through 1 session after the release, or through 5 "
                   "sessions after the expected date if none has come; 5% per name, at most 20 "
                   "(nearest expected dates first), rest in SPY (pre-registered v10, trial 216).")
    reference = ("Frazzini & Lamont (2007) 'The Earnings Announcement Premium and Trading Volume', "
                 "NBER WP 13090; Barber, De George, Lehavy & Trueman (2013) 'The Earnings Announcement "
                 "Premium Around the Globe', Journal of Financial Economics")
    requires = ("earnings_releases",)
    defaults = {"lead": 10, "after": 1, "wait": 5, "slot": 0.05, "max_names": 20}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        ev = _synthetic_events(panel, period=63)
        return {"earnings_releases": pd.DataFrame(1.0, index=panel.close.index,
                                                  columns=panel.close.columns).where(ev)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "earnings_releases" not in inputs:
            raise ValueError("earnings_premium needs inputs['earnings_releases'] from "
                             "experiments.provider_edgar_v10")
        p = self.params
        report = inputs["earnings_releases"].reindex(index=panel.close.index, columns=panel.close.columns)
        dist = premium_distance(report, p["lead"], p["after"], p["wait"])
        active = dist.notna() & without(eligible(panel))
        zeros = pd.DataFrame(0.0, index=dist.index, columns=dist.columns)
        picks = most_recent_slots(dist, zeros, active, p["max_names"])
        w, n = _event_book(picks, max_weight=p["slot"])
        return StrategySignal(w, diagnostics={"avg_names": float(n.mean()),
                                              "pct_days_full": float((n >= p["max_names"]).mean()),
                                              "n_releases": float(report.notna().sum().sum())})
