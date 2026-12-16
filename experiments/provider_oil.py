"""Signal provider for the suite v10 oil timing rule (trial 209).

- ``oil_price``: daily WTI spot (FRED ``DCOILWTICO``) observations with the
  session each becomes usable (the first panel session strictly after the
  observation date: the pre-registered one-session lag). Negative prices
  (April 2020) are kept as reported.

Rule: docs/research/PREREGISTRATION_v10.md, section A.
"""
from __future__ import annotations

import pandas as pd

from data.macro import load_fred_series
from experiments.providers import register_signal_provider

SERIES = "DCOILWTICO"


def oil_observations(raw: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Observations (index = observation date) with columns ``price`` and
    ``usable`` (first session of ``index`` strictly after the date; NaT past
    the end of ``index``). Missing observations are dropped."""
    s = raw.dropna().sort_index().astype(float)
    index = pd.DatetimeIndex(index)
    pos = index.searchsorted(s.index, side="right")
    usable = pd.DatetimeIndex([index[p] if p < len(index) else pd.NaT for p in pos])
    return pd.DataFrame({"price": s.to_numpy(), "usable": usable}, index=s.index)


@register_signal_provider("oil_price")
def oil_price(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    raw = load_fred_series(SERIES, refresh=refresh)
    out = oil_observations(raw, panel.close.index)
    return out, {"oil_first_obs_year": float(out.index[0].year) if len(out) else float("nan"),
                 "oil_n_nonpositive": float((out["price"] <= 0).sum())}
