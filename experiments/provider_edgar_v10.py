"""Signal providers for the v10 SEC EDGAR event strategies (section C of
``docs/research/PREREGISTRATION_v10.md``, trials 214-216).

* ``edgar_cfo_departures``  1.0 on the event session of every 8-K / 8-K/A
  with item 5.02, filed while the ticker was a member (membership on the last
  session at or before the filing date), whose primary document mentions a
  CFO departure (``data.edgar_text.is_cfo_departure``). Event session: the
  ``earnings_ear`` acceptance-time rule (``provider_edgar_events.event_positions``).
* ``edgar_comment_letters`` 1.0 on the session after the filing date of every
  ``UPLOAD`` filing (SEC staff comment letter), if the ticker is a member on
  that session.
* ``earnings_releases``     1.0 on the event session of every 8-K item-2.02
  release, deduplicated as in ``earnings_ear`` / ``earnings_delay``; the
  ``earnings_premium`` strategy derives the expected dates from it.

Every frame is date x ticker on the panel's index and columns and uses only
filings public by the close of the date a value sits on. Strategies apply the
one-session execution lag through the engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .provider_earnings import MARKET
from .provider_edgar_events import EIGHT_K, earnings_sessions, event_frame, has_item
from .providers import register_signal_provider

DEPARTURE_ITEM = "5.02"
COMMENT_LETTER_FORM = "UPLOAD"


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def member_on(membership: pd.DataFrame, tickers: pd.Series, dates: pd.Series) -> np.ndarray:
    """True where ``tickers[i]`` is a member on the last session at or before
    ``dates[i]`` (False before the panel starts or for unknown tickers)."""
    idx = membership.index
    pos = idx.searchsorted(pd.DatetimeIndex(pd.to_datetime(dates)), side="right") - 1
    col = {c: j for j, c in enumerate(membership.columns)}
    j = tickers.map(col)
    ok = (pos >= 0) & j.notna().to_numpy()
    out = np.zeros(len(tickers), dtype=bool)
    m = membership.to_numpy()
    out[ok] = m[pos[ok], j[ok].astype(int).to_numpy()]
    return out


def departure_filings(filings: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """8-K / 8-K/A filings with item 5.02 filed while the ticker was a member."""
    f = filings[filings["form"].isin(EIGHT_K) & has_item(filings["items"], DEPARTURE_ITEM)]
    return f[member_on(membership, f["ticker"], f["filingDate"])]


def comment_letter_frame(filings: pd.DataFrame, membership: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1.0 on the session after each ``UPLOAD`` filing date (members on that
    session only); also returns the events kept with their ``session``."""
    index, columns = membership.index, membership.columns
    out = np.full((len(index), len(columns)), np.nan)
    col = {c: j for j, c in enumerate(columns)}
    f = filings[(filings["form"] == COMMENT_LETTER_FORM) & filings["ticker"].isin(col)].copy()
    fd = pd.DatetimeIndex(pd.to_datetime(f["filingDate"]))
    pos = index.searchsorted(fd, side="right")
    inside = (fd >= index[0]) & (pos < len(index)) if len(index) else np.zeros(len(f), dtype=bool)
    f, pos = f[inside], pos[inside]
    j = f["ticker"].map(col).to_numpy(int)
    member = membership.to_numpy()[pos, j] if len(f) else np.zeros(0, dtype=bool)
    f, pos, j = f[member], pos[member], j[member]
    out[pos, j] = 1.0
    kept = f.assign(session=index[pos])
    return pd.DataFrame(out, index=index, columns=list(columns)), kept


def release_frame(filings: pd.DataFrame, index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """1.0 on each deduplicated 8-K item-2.02 release session."""
    out = np.full((len(index), len(columns)), np.nan)
    col = {c: j for j, c in enumerate(columns)}
    for t, pos in earnings_sessions(filings[filings["ticker"].isin(col)], index).items():
        out[pos, col[t]] = 1.0
    return pd.DataFrame(out, index=index, columns=list(columns))


def _per_year(sessions: pd.Series) -> pd.Series:
    s = pd.to_datetime(pd.Series(sessions))
    return s.groupby(s.dt.year).size().astype(float) if len(s) else pd.Series(dtype=float)


# ── providers ────────────────────────────────────────────────────────────────

def _load(panel, refresh: bool, forms=None):
    from data.sec_filings import load_filings

    tickers = [t for t in panel.close.columns if t != MARKET]
    return tickers, load_filings(tickers, forms=forms, refresh=refresh)


@register_signal_provider("edgar_cfo_departures")
def edgar_cfo_departures(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    from data.edgar_text import load_cfo_texts

    tickers, filings = _load(panel, refresh, forms=EIGHT_K)
    f = departure_filings(filings, panel.membership)
    texts = load_cfo_texts(f[["cik", "accessionNumber"]], download=kw.get("download", True))
    f = f.merge(texts[["accessionNumber", "cfo_departure", "stems"]], on="accessionNumber", how="left")
    hits = f[f["cfo_departure"].fillna(False).astype(bool)]
    frame, kept = event_frame(hits, panel.close.index, panel.close.columns)
    diag = {"n_502_member_filings": float(len(f)),
            "n_texts": float(f["cfo_departure"].notna().sum()),
            "pct_cfo_departure": float(hits.shape[0] / max(f["cfo_departure"].notna().sum(), 1)),
            "pct_retire_only": float((hits["stems"] == "retire").mean()) if len(hits) else 0.0,
            "n_events": float(len(kept)),
            "n_tickers_with_events": float(kept["ticker"].nunique()) if len(kept) else 0.0,
            "events_per_year": _per_year(kept["session"]) if len(kept) else pd.Series(dtype=float)}
    return frame, diag


@register_signal_provider("edgar_comment_letters")
def edgar_comment_letters(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh, forms=(COMMENT_LETTER_FORM,))
    frame, kept = comment_letter_frame(filings, panel.membership)
    return frame, {"n_upload_filings": float(len(filings)),
                   "n_events": float(len(kept)),
                   "n_tickers_with_events": float(kept["ticker"].nunique()) if len(kept) else 0.0,
                   "events_per_year": _per_year(kept["session"]) if len(kept) else pd.Series(dtype=float)}


@register_signal_provider("earnings_releases")
def earnings_releases(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh, forms=EIGHT_K)
    frame = release_frame(filings, panel.close.index, panel.close.columns)
    n = frame.notna()
    return frame, {"n_releases": float(n.sum().sum()),
                   "n_tickers": float(n.any().sum()),
                   "releases_per_year": n.sum(axis=1).groupby(frame.index.year).sum().astype(float)}
