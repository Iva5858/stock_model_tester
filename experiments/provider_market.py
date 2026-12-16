"""Signal providers for market-state and calendar-event strategies (suite v4).

- ``fomc_days``: scheduled FOMC announcement dates (known in advance).
- ``vix_term``: daily VIX and VIX3M closes aligned to the panel's dates.
- ``dividend_events``: ex-dividend dates per stock (date x ticker bool).
"""
from __future__ import annotations

import pandas as pd

from data.events import load_dividends, load_fomc_dates, load_vix_term
from experiments.providers import register_signal_provider


@register_signal_provider("fomc_days")
def fomc_days(panel, execution_lag: int = 1, **kw):
    dates = load_fomc_dates()
    in_range = dates[(dates >= panel.close.index[0]) & (dates <= panel.close.index[-1])]
    return dates, {"n_meetings_in_sample": float(len(in_range))}


@register_signal_provider("vix_term")
def vix_term(panel, execution_lag: int = 1, **kw):
    v = load_vix_term()
    # Same-day closes are aligned; at most 3 sessions of forward fill for holidays/data gaps.
    out = v.reindex(panel.close.index).ffill(limit=3)
    return out, {"vix3m_start": float(out["vix3m"].first_valid_index().year)
                 if out["vix3m"].notna().any() else float("nan")}


@register_signal_provider("dividend_events")
def dividend_events(panel, execution_lag: int = 1, **kw):
    tickers = [t for t in panel.close.columns if t != "SPY"]
    div = load_dividends(tickers)
    events = div.notna().reindex(columns=panel.close.columns, fill_value=False)
    return events, {"n_payers_ever": float(events.any().sum()),
                    "n_events": float(events.sum().sum())}
