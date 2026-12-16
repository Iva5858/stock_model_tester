"""Signal provider ``short_volume``: abnormal FINRA short-sale ratio (v9 trial 196).

Data: FINRA Reg SHO daily short-sale volume (``data/finra_short.py``), the
Nasdaq (FNSQ) and NYSE (FNYX) TRF files summed. For each ticker and file
day *d*: short ratio = ShortVolume / TotalVolume. A day whose total volume
is below 10,000 shares is ignored (treated as missing).

Score at session *t* (pre-registered): mean ratio over the last 5 file days
minus the mean over the last 63 file days, both through the file day before
*t* (day *d*'s file is posted that evening, so it is usable from session
*d+1*). The 63-day window needs at least 40 valid (non-ignored) days; each
mean averages the valid days of its window. "File days" are the days with
published FINRA files, i.e. the trading days in the data (see Deviations
196 in ``docs/research/PREREGISTRATION_v9.md``).

Evidence: Diether, Lee & Werner (2009, RFS); Boehmer, Jones & Zhang (2008, JF).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import finra_short

from .providers import register_signal_provider

SHORT_WINDOW = 5
LONG_WINDOW = 63
MIN_LONG_OBS = 40
MIN_VOLUME = 10_000
MAX_STALE_DAYS = 10   # calendar days a file day's score may be carried over a data gap


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def short_ratio_frame(rows: pd.DataFrame, min_volume: float = MIN_VOLUME) -> pd.DataFrame:
    """File day x ticker short ratio; NaN where absent or total volume < ``min_volume``.

    ``rows`` has date, symbol, short_volume, total_volume (venues already
    summed, as ``finra_short`` caches them).
    """
    if rows.empty:
        return pd.DataFrame(dtype=float)
    r = rows[rows["total_volume"] >= min_volume]
    ratio = (r["short_volume"] / r["total_volume"]).astype(float)
    out = pd.DataFrame({"date": pd.to_datetime(r["date"]), "symbol": r["symbol"], "ratio": ratio})
    out = out.pivot_table(index="date", columns="symbol", values="ratio", aggfunc="mean")
    # keep every file day as a row, also those where all names were filtered
    days = pd.DatetimeIndex(sorted(pd.to_datetime(rows["date"]).unique()))
    return out.reindex(days).sort_index()


def abnormal_ratio(ratio: pd.DataFrame, short: int = SHORT_WINDOW, long: int = LONG_WINDOW,
                   min_obs: int = MIN_LONG_OBS) -> pd.DataFrame:
    """Per file day *d*: mean over the last ``short`` file days through *d*
    minus the mean over the last ``long`` file days through *d* (valid days
    only; NaN unless at least ``min_obs`` of the ``long`` are valid)."""
    s = ratio.rolling(short, min_periods=1).mean()
    lg = ratio.rolling(long, min_periods=min_obs).mean()
    return s - lg


def to_sessions(score: pd.DataFrame, index: pd.DatetimeIndex, columns,
                max_stale_days: int = MAX_STALE_DAYS) -> pd.DataFrame:
    """Value at session *t* = the score of the last file day strictly before *t*.

    That is the d+1 rule: a file for day *d* is first used at the session
    after *d*. Scores older than ``max_stale_days`` calendar days (a data
    gap or the end of the cache) are dropped.
    """
    cols = list(columns)
    if score.empty or len(index) == 0:
        return pd.DataFrame(np.nan, index=index, columns=cols)
    score = score.sort_index().reindex(columns=cols)
    pos = score.index.searchsorted(index, side="left") - 1
    vals = np.full((len(index), len(cols)), np.nan)
    ok = pos >= 0
    vals[ok] = score.to_numpy()[pos[ok]]
    src = pd.DatetimeIndex(np.where(ok, score.index.values[np.clip(pos, 0, None)], np.datetime64("NaT", "ns")))
    stale = ~ok | ((index - src) > pd.Timedelta(days=max_stale_days))
    vals[np.asarray(stale)] = np.nan
    return pd.DataFrame(vals, index=index, columns=cols)


# ── provider ─────────────────────────────────────────────────────────────────

@register_signal_provider("short_volume")
def short_volume(panel, execution_lag: int = 1, refresh: bool = False,
                 rows: pd.DataFrame | None = None, **kwargs):
    """date x ticker abnormal short ratio, point in time (see module doc).

    ``execution_lag`` is applied by the engine; the d+1 file lag here is
    separate and always on. ``rows`` can be passed to skip the cache
    (tests). The cache is downloaded (resumably) when ``refresh`` is set
    or when it is empty.
    """
    index, columns = panel.close.index, panel.close.columns
    if rows is None:
        rows = finra_short.load_short_volume()
        if refresh or rows.empty:
            finra_short.download()
            rows = finra_short.load_short_volume()
    rows = rows[rows["symbol"].isin(set(columns))]
    ratio = short_ratio_frame(rows)
    score = abnormal_ratio(ratio)
    signal = to_sessions(score, index, columns)

    member = panel.membership.reindex(index=index, columns=columns).fillna(False).astype(bool)
    if "SPY" in member.columns:
        member["SPY"] = False
    n_members = member.sum(axis=1)
    covered = (signal.notna() & member).sum(axis=1)
    share = (covered / n_members.where(n_members > 0))
    year = index.year
    diag = {
        "file_days": float(len(ratio)),
        "first_file_day": str(ratio.index.min().date()) if len(ratio) else "",
        "last_file_day": str(ratio.index.max().date()) if len(ratio) else "",
        "tickers_with_data": float(ratio.notna().any().sum()) if len(ratio) else 0.0,
        "coverage_of_members_by_year": share.groupby(year).mean(),
        "names_with_signal_by_year": covered.groupby(year).mean(),
        "avg_coverage_since_2010": float(share[index >= "2010-01-01"].mean())
        if (index >= "2010-01-01").any() else 0.0,
    }
    return signal, diag
