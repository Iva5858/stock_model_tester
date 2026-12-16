"""Signal provider for pre-registration v9 trial 207 ``split_drift``
(``docs/research/PREREGISTRATION_v9.md``, section E).

* ``splits`` -> date x ticker split ratio on each ex-date (2.0 = 2-for-1,
  0.1 = 1-for-10 reverse), NaN elsewhere. The ratios are Yahoo's ``Stock
  Splits`` action, cached by ``data.sec_fundamentals.load_price_actions``
  (the same cache the split-robust market caps use). A split is announced
  weeks before its ex-date, so the ratio is public on the ex-date itself;
  the strategy decides at that close and, with ``execution_lag=1``, buys at
  the next close.

An ex-date that is not a panel session maps to the next session. The cache
starts in 2007 (the loader's default start), so there are no events before.

Providers take ``(panel, execution_lag=1, **kw)`` and honour ``kw["refresh"]``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.sec_fundamentals import load_price_actions
from experiments.providers import register_signal_provider


def split_events(splits: pd.DataFrame, index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """Ratios (> 0) placed on the first panel session on or after each ex-date; NaN elsewhere."""
    out = pd.DataFrame(np.nan, index=index, columns=columns)
    for col in splits.columns.intersection(out.columns):
        s = splits[col].dropna()
        s = s[s > 0]
        if s.empty:
            continue
        pos = index.searchsorted(pd.DatetimeIndex(s.index))
        keep = pos < len(index)
        out.iloc[pos[keep], out.columns.get_loc(col)] = s.to_numpy()[keep]
    return out


@register_signal_provider("splits")
def splits(panel, execution_lag: int = 1, refresh: bool = False, **kw) -> tuple[pd.DataFrame, dict]:
    c = panel.close
    tickers = [t for t in c.columns if t != "SPY"]
    _, raw = load_price_actions(tickers, refresh=refresh)
    frame = split_events(raw, c.index, c.columns)
    ev = frame.stack().dropna()
    years = ev.index.get_level_values(0).year
    diag = {"events_per_year": ev.groupby(years).size().rename("events"),
            "forward_per_year": ev[ev > 1].groupby(years[ev.to_numpy() > 1]).size().rename("forward"),
            "n_events": float(len(ev)), "n_forward": float((ev > 1).sum()),
            "n_reverse": float((ev < 1).sum()),
            "tickers_covered": float(len(raw.columns)),
            "first_cached_date": str(raw.index.min().date()) if len(raw.index) else ""}
    return frame, diag
