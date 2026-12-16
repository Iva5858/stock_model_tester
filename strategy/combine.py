"""Combine strategy return streams (forecast/strategy combination, rpaper_1).

Works on net return series, so each component keeps its own costs. Weights
are inverse trailing volatility (naive risk parity), re-estimated monthly
using only returns observed before the rebalance, applied from the next day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_parity_blend(returns: dict[str, pd.Series], window: int = 252,
                      rf: pd.Series | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Return (blended daily returns, weights used each day)."""
    df = pd.DataFrame(returns).dropna(how="all")
    rf_al = rf.reindex(df.index).fillna(0.0) if rf is not None else 0.0
    ex = df.sub(rf_al, axis=0)
    vol = ex.rolling(window, min_periods=window // 2).std()
    inv = 1.0 / vol.where(vol > 0)
    w = inv.div(inv.sum(axis=1), axis=0)
    month = pd.Series(df.index.month + 100 * df.index.year, index=df.index)
    first = month != month.shift(1)
    w = w.where(first).ffill().shift(1)          # decided at month start, used from next day
    # a component with no return yet (or any more) drops out; the rest are renormalised
    w = w.where(df.notna())
    w = w.div(w.sum(axis=1), axis=0)
    blended = (w * df).sum(axis=1, min_count=1)
    have = w.notna().any(axis=1)
    return blended[have], w[have]
