"""Signal provider ``earnings_ear``: the earnings-announcement return (EAR)
of every 8-K item 2.02 filing, placed on the first date it is fully known.

Timing (pre-registration v4, row 2a)
------------------------------------
* Event day d0 = first trading session whose close reflects the filing:
  accepted before 16:00 America/New_York on a trading day -> that day;
  otherwise (after the close, weekend, holiday) -> the next session.
* EAR = sum over d0-1, d0, d0+1 of (stock return - SPY return), close to
  close. It is known at the close of d0+1, so it is stored on that date.
* Several filings of one stock within 5 sessions (e.g. an 8-K/A right after
  the 8-K) count once: the first is kept.

The output frame is date x ticker (the panel's index and columns), NaN
except on EAR dates. Strategies apply their own execution lag through the
engine; nothing here looks past the close of the date a value is stored on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.providers import register_signal_provider

MARKET = "SPY"
CLOSE_TIME_HOURS = 16.0
DEDUP_SESSIONS = 5


def event_day_positions(accepted_et: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Row position in ``index`` of d0 for each naive-Eastern acceptance time.

    Returns -1 when d0 falls after the end of ``index``."""
    ts = pd.to_datetime(pd.Series(accepted_et)).reset_index(drop=True)
    day = ts.dt.normalize()
    hours = (ts - day) / pd.Timedelta(hours=1)
    before_close = (hours < CLOSE_TIME_HOURS).to_numpy()
    days = pd.DatetimeIndex(day)
    left = index.searchsorted(days, side="left")    # first session >= that calendar day
    right = index.searchsorted(days, side="right")  # first session > that calendar day
    pos = np.where(before_close, left, right)
    pos = np.where(ts.isna().to_numpy(), len(index), pos)
    return np.where(pos >= len(index), -1, pos).astype(int)


def dedup_positions(pos: np.ndarray, window: int = DEDUP_SESSIONS) -> np.ndarray:
    """Boolean keep-mask for one stock's sorted d0 positions: an event within
    ``window`` sessions of the last kept event is dropped."""
    keep = np.zeros(len(pos), dtype=bool)
    last = None
    for i, p in enumerate(pos):
        if last is None or p - last > window:
            keep[i] = True
            last = p
    return keep


def ear_frame(events: pd.DataFrame, returns: pd.DataFrame, market: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the date x ticker EAR frame.

    ``events`` needs columns ``ticker`` and ``accepted_et`` (naive Eastern).
    Returns ``(ear, kept_events)``; ``kept_events`` has one row per event used
    with its d0 date and EAR."""
    index = returns.index
    out = pd.DataFrame(np.nan, index=index, columns=returns.columns)
    ev = events[events["ticker"].isin(returns.columns)].copy()
    if ev.empty:
        return out, ev.assign(d0=pd.NaT, ear=np.nan)
    ev["pos"] = event_day_positions(ev["accepted_et"], index)
    ev = ev[ev["pos"] >= 0].sort_values(["ticker", "pos", "accepted_et"])
    ev = ev[ev.groupby("ticker", group_keys=False)["pos"].apply(
        lambda s: pd.Series(dedup_positions(s.to_numpy()), index=s.index))]
    # needs d0-1 and d0+1 inside the panel
    ev = ev[(ev["pos"] >= 1) & (ev["pos"] + 1 < len(index))]
    if ev.empty:
        return out, ev.drop(columns="pos").assign(d0=pd.NaT, ear=np.nan)
    excess = returns.sub(market, axis=0).to_numpy(dtype=float)
    col = {c: j for j, c in enumerate(returns.columns)}
    j = ev["ticker"].map(col).to_numpy(dtype=int)
    p = ev["pos"].to_numpy(dtype=int)
    ear = excess[p - 1, j] + excess[p, j] + excess[p + 1, j]   # NaN if any day missing
    ev["d0"] = index[p]
    ev["ear"] = ear
    ok = np.isfinite(ear)
    vals = out.to_numpy(copy=True)
    vals[p[ok] + 1, j[ok]] = ear[ok]
    out = pd.DataFrame(vals, index=index, columns=returns.columns)
    return out, ev[ok].drop(columns="pos")


@register_signal_provider("earnings_ear")
def earnings_ear(panel, execution_lag: int = 1, **kwargs):
    from data.sec_filings import load_earnings_filings

    tickers = [t for t in panel.close.columns if t != MARKET]
    filings = load_earnings_filings(tickers, refresh=kwargs.get("refresh", False))
    rets = panel.returns("cc")
    if MARKET not in rets.columns:
        raise ValueError("earnings_ear needs the SPY column in the panel")
    market = rets[MARKET]
    ear, kept = ear_frame(filings[["ticker", "accepted_et"]], rets.drop(columns=[MARKET]), market)
    ear[MARKET] = np.nan
    ear = ear[panel.close.columns]

    matched = sorted(set(filings["ticker"]))
    per_year = kept.groupby(kept["d0"].dt.year).size() if len(kept) else pd.Series(dtype=float)
    diagnostics = {
        "n_filings_2_02": float(len(filings)),
        "n_events": float(len(kept)),
        "pct_tickers_matched": float(len(matched) / max(len(tickers), 1)),
        "pct_tickers_with_events": float(kept["ticker"].nunique() / max(len(tickers), 1)) if len(kept) else 0.0,
        "events_per_year": per_year.astype(float),
        "ear_mean": float(kept["ear"].mean()) if len(kept) else float("nan"),
        "ear_std": float(kept["ear"].std()) if len(kept) else float("nan"),
    }
    return ear, diagnostics
