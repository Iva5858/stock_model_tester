"""Signal providers for macro-timing strategies (suite v6).

- ``credit_spread``: Moody's Baa corporate yield minus 10-year Treasury (credit spread) (FRED ``BAA10Y``) on the
  panel's sessions, with the pre-registered one-session publication lag.
"""
from __future__ import annotations

import pandas as pd

from data.macro import load_fred_series
from experiments.providers import register_signal_provider

SERIES = "BAA10Y"   # pre-registered HY OAS is unavailable before 2023 on FRED (v6 deviation 1)


def align_lagged(series: pd.Series, index: pd.DatetimeIndex, ffill_limit: int = 5) -> pd.Series:
    """Point-in-time alignment of a daily series observed on date ``d``.

    The value for observation date ``d`` becomes usable at the close of the
    first panel session strictly after ``d`` (one-session publication lag).
    If several observations map to the same session the latest one wins.
    Gaps are forward-filled for at most ``ffill_limit`` sessions.
    """
    s = series.dropna().sort_index()
    out = pd.Series(float("nan"), index=index, dtype=float)
    if s.empty or len(index) == 0:
        return out
    pos = index.searchsorted(s.index, side="right")
    keep = pos < len(index)
    mapped = pd.Series(s.to_numpy()[keep], index=pos[keep])
    mapped = mapped[~mapped.index.duplicated(keep="last")]
    out.iloc[mapped.index.to_numpy()] = mapped.to_numpy()
    return out.ffill(limit=ffill_limit)


@register_signal_provider("credit_spread")
def credit_spread(panel, execution_lag: int = 1, **kw):
    raw = load_fred_series(SERIES, refresh=kw.get("refresh", False))
    out = align_lagged(raw, panel.close.index, ffill_limit=5)
    first = out.first_valid_index()
    return out, {"spread_first_obs_year": float(raw.dropna().index[0].year) if raw.notna().any() else float("nan"),
                 "spread_first_usable_year": float(first.year) if first is not None else float("nan"),
                 "spread_coverage": float(out.notna().mean()) if len(out) else 0.0}
