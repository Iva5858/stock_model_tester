"""Signal providers for the SEC EDGAR filing-metadata strategies (suite v9,
section A of ``docs/research/PREREGISTRATION_v9.md``, trials 192-195).

All four read the company submissions metadata (``data.sec_filings.load_filings``)
and place every filing on its **event session**, the first session whose
close reflects it (the ``earnings_ear`` rule): accepted before 16:00 Eastern
on a trading day -> that session, otherwise the next one. Filings with no
acceptance time (EDGAR stores 00:00 Eastern before about 2002) are treated
as accepted after the close of their filing date, i.e. the next session.

* ``edgar_restatements``  1.0 on the event session of every 8-K / 8-K/A
  whose items include 4.02 (non-reliance on financial statements).
* ``edgar_late_filings``  1.0 on the event session of every NT 10-K / NT 10-Q.
* ``earnings_delay``      a dict of three frames built from the 8-K item-2.02
  events (deduplicated as in ``earnings_ear``):
  ``report`` (1.0 on each event session), ``early`` (days early on the event
  session of an early release) and ``late`` (1.0 on the session a release is
  declared late).
* ``filing_size_change``  |ln(size_t / size_{t-1})| of each 10-K versus the
  firm's previous 10-K, from its event session, valid for 12 months.

Every frame is date x ticker on the panel's index and columns and uses only
filings accepted by the close of the date a value sits on. Strategies apply
the one-session execution lag through the engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .provider_earnings import MARKET, dedup_positions, event_day_positions
from .providers import register_signal_provider

RESTATEMENT_ITEM = "4.02"
EIGHT_K = ("8-K", "8-K/A")
LATE_FORMS = ("NT 10-K", "NT 10-Q")
EARNINGS_ITEM = "2.02"
#: 10-K405 was the 10-K variant used until 2003 (box checked for late Section 16 reports)
ANNUAL_FORMS = ("10-K", "10-K405")

# earnings_delay (pre-registered, trial 194)
PRIOR_MIN_DAYS, PRIOR_MAX_DAYS = 350, 380   # the same-quarter release a year earlier
YEAR_DAYS = 364                             # expected = that release + 364 days
LATE_SESSIONS = 5                           # late once 5 sessions after expected have closed
LATE_LOOKBACK_DAYS = 30                     # ... with no release since expected - 30 days
EARLY_DAYS = 5                              # early: >= 5 calendar days before expected

# filing_size_change (pre-registered, trial 195)
SIZE_VALID_MONTHS = 12

AFTER_CLOSE = pd.Timedelta(hours=20)


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def has_item(items: pd.Series, item: str) -> pd.Series:
    """True where the comma-separated 8-K ``items`` list contains ``item`` exactly."""
    return items.fillna("").astype(str).str.split(",").apply(
        lambda xs: item in [x.strip() for x in xs]).astype(bool)


def acceptance_time(filings: pd.DataFrame) -> pd.Series:
    """Acceptance time (naive Eastern); 00:00 (EDGAR's "no time recorded")
    becomes 20:00 of the filing date, i.e. after the close."""
    acc = pd.to_datetime(filings["accepted_et"])
    fd = pd.to_datetime(filings["filingDate"])
    unknown = acc.isna() | (acc == acc.dt.normalize())
    return acc.where(~unknown, fd.dt.normalize() + AFTER_CLOSE)


def event_positions(filings: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Row position in ``index`` of each filing's event session; -1 when the
    session is after the end of ``index`` or the filing precedes its start."""
    acc = acceptance_time(filings).reset_index(drop=True)
    pos = event_day_positions(acc, index)
    if len(index):
        before = (acc.dt.normalize() < index[0]).to_numpy()
        pos = np.where(before, -1, pos)
    return pos


def event_frame(filings: pd.DataFrame, index: pd.DatetimeIndex, columns,
                values: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Date x ticker frame with ``values`` (default 1.0) on each filing's event
    session, NaN elsewhere (several on one session: the last one's value).
    Also returns the filings kept, with their ``session``."""
    out = np.full((len(index), len(columns)), np.nan)
    col = {c: j for j, c in enumerate(columns)}
    f = filings[filings["ticker"].isin(col)].copy()
    f["_v"] = 1.0 if values is None else values.reindex(f.index).to_numpy(dtype=float)
    f["_pos"] = event_positions(f, index) if len(f) else np.array([], dtype=int)
    f = f[f["_pos"] >= 0]
    if len(f):
        out[f["_pos"].to_numpy(int), f["ticker"].map(col).to_numpy(int)] = f["_v"].to_numpy(float)
    kept = f.assign(session=index[f["_pos"].to_numpy(int)]).drop(columns=["_v", "_pos"])
    return pd.DataFrame(out, index=index, columns=list(columns)), kept


def restatement_filings(filings: pd.DataFrame) -> pd.DataFrame:
    return filings[filings["form"].isin(EIGHT_K) & has_item(filings["items"], RESTATEMENT_ITEM)]


def late_filings(filings: pd.DataFrame) -> pd.DataFrame:
    return filings[filings["form"].isin(LATE_FORMS)]


def earnings_sessions(filings: pd.DataFrame, index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Per ticker, the sorted event-session positions of its 8-K item-2.02
    filings, deduplicated like ``earnings_ear`` (a release within 5 sessions
    of the last kept one is the same release)."""
    ev = filings[filings["form"].isin(EIGHT_K) & has_item(filings["items"], EARNINGS_ITEM)].copy()
    ev["_pos"] = event_positions(ev, index) if len(ev) else np.array([], dtype=int)
    ev = ev[ev["_pos"] >= 0]
    out = {}
    for t, g in ev.groupby("ticker"):
        pos = np.sort(g["_pos"].to_numpy(int))
        out[t] = pos[dedup_positions(pos)]
    return out


def delay_states(pos: np.ndarray, index: pd.DatetimeIndex) -> tuple[dict[int, float], list[int]]:
    """Early and late signals of one stock from its sorted release sessions.

    Expected date of a release = the release 350-380 calendar days before it
    (the one closest to 364 days if several) + 364 days.

    * early: a release >= 5 calendar days before its expected date ->
      ``{session position: days early}``.
    * late: for each release j, expected E = date_j + 364; at the 5th session
      after E, if no release has occurred since E - 30 days -> that session's
      position (only sessions inside ``index``).
    """
    dates = index[pos] if len(pos) else pd.DatetimeIndex([])
    day = dates.values.astype("datetime64[D]").astype(np.int64)
    early: dict[int, float] = {}
    for i in range(len(pos)):
        gap = day[i] - day[:i]
        cand = np.nonzero((gap >= PRIOR_MIN_DAYS) & (gap <= PRIOR_MAX_DAYS))[0]
        if len(cand) == 0:
            continue
        j = cand[np.argmin(np.abs(gap[cand] - YEAR_DAYS))]
        days_early = int(day[j] + YEAR_DAYS - day[i])
        if days_early >= EARLY_DAYS:
            early[int(pos[i])] = float(days_early)
    late: list[int] = []
    for j in range(len(pos)):
        expected = dates[j] + pd.Timedelta(days=YEAR_DAYS)
        trigger = int(index.searchsorted(expected, side="right")) + LATE_SESSIONS - 1
        if trigger >= len(index):
            continue
        since = (day >= day[j] + YEAR_DAYS - LATE_LOOKBACK_DAYS) & (pos <= trigger)
        if not since.any():
            late.append(trigger)
    return early, sorted(set(late))


def earnings_delay_frames(filings: pd.DataFrame, index: pd.DatetimeIndex, columns) -> dict[str, pd.DataFrame]:
    """The ``earnings_delay`` input: ``report``, ``early`` and ``late`` frames."""
    shape = (len(index), len(columns))
    report, early, late = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    col = {c: j for j, c in enumerate(columns)}
    for t, pos in earnings_sessions(filings[filings["ticker"].isin(col)], index).items():
        j = col[t]
        report[pos, j] = 1.0
        e, lt = delay_states(pos, index)
        for p, v in e.items():
            early[p, j] = v
        late[lt, j] = 1.0
    mk = lambda a: pd.DataFrame(a, index=index, columns=list(columns))  # noqa: E731
    return {"report": mk(report), "early": mk(early), "late": mk(late)}


def size_change_events(filings: pd.DataFrame) -> pd.DataFrame:
    """One row per 10-K with ``change`` = |ln(size / previous 10-K's size)|."""
    k = filings[filings["form"].isin(ANNUAL_FORMS) & (filings["size"] > 0)].copy()
    k["_acc"] = acceptance_time(k)
    k = k.sort_values(["ticker", "_acc", "accessionNumber"])
    prev = k.groupby("ticker")["size"].shift(1)
    k["change"] = np.abs(np.log(k["size"] / prev))
    return k.drop(columns="_acc")


def size_change_frame(filings: pd.DataFrame, index: pd.DatetimeIndex, columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Date x ticker score: the latest 10-K's size change from its event
    session, NaN once 12 months have passed since that session (or before
    the first 10-K with a predecessor). 10-Ks accepted before the panel
    starts count from the day after (they only matter for validity)."""
    ev = size_change_events(filings[filings["ticker"].isin(set(columns))])
    if len(index) == 0 or ev.empty:
        return pd.DataFrame(np.nan, index=index, columns=list(columns)), ev.assign(session=pd.NaT)
    acc = acceptance_time(ev)
    pos = event_day_positions(acc.reset_index(drop=True), index)
    pre = (acc.dt.normalize() < index[0]).to_numpy()
    session = pd.Series(pd.NaT, index=ev.index, dtype="datetime64[ns]")
    inside = (~pre) & (pos >= 0)
    session[inside] = index[pos[inside]]
    session[pre] = (acc[pre].dt.normalize() + pd.Timedelta(days=1)).astype("datetime64[ns]")
    ev = ev.assign(session=session).dropna(subset=["session"])
    ev = ev.assign(until=ev["session"] + pd.DateOffset(months=SIZE_VALID_MONTHS))
    out = pd.DataFrame(np.nan, index=index, columns=list(columns))
    idx = pd.DatetimeIndex(index)
    for t, g in ev.groupby("ticker"):
        g = g.drop_duplicates("session", keep="last").set_index("session").sort_index()
        grid = g.index.union(idx)
        val = g["change"].reindex(grid).ffill().reindex(idx)
        until = g["until"].reindex(grid).ffill().reindex(idx)
        out[t] = val.where(idx < until).to_numpy()
    return out, ev


# ── providers ────────────────────────────────────────────────────────────────

def _load(panel, refresh: bool):
    from data.sec_filings import load_filings

    tickers = [t for t in panel.close.columns if t != MARKET]
    return tickers, load_filings(tickers, refresh=refresh)


def _per_year(sessions: pd.Series) -> pd.Series:
    s = pd.to_datetime(sessions)
    return s.groupby(s.dt.year).size().astype(float) if len(s) else pd.Series(dtype=float)


def _event_diagnostics(kept: pd.DataFrame, tickers, filings) -> dict:
    return {"n_filings": float(len(filings)),
            "n_events": float(len(kept)),
            "n_tickers_with_events": float(kept["ticker"].nunique()) if len(kept) else 0.0,
            "pct_tickers_matched": float(1 - len(filings.attrs.get("unmatched", [])) / max(len(tickers), 1)),
            "events_per_year": _per_year(kept["session"]) if len(kept) else pd.Series(dtype=float)}


@register_signal_provider("edgar_restatements")
def edgar_restatements(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh)
    f = restatement_filings(filings)
    frame, kept = event_frame(f, panel.close.index, panel.close.columns)
    return frame, _event_diagnostics(kept, tickers, f)


@register_signal_provider("edgar_late_filings")
def edgar_late_filings(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh)
    f = late_filings(filings)
    frame, kept = event_frame(f, panel.close.index, panel.close.columns)
    return frame, _event_diagnostics(kept, tickers, f)


@register_signal_provider("earnings_delay")
def earnings_delay(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh)
    frames = earnings_delay_frames(filings, panel.close.index, panel.close.columns)
    diag = {}
    for k, f in frames.items():
        n = f.notna()
        per_year = n.sum(axis=1).groupby(f.index.year).sum().astype(float)
        diag[f"n_{k}"] = float(n.sum().sum())
        diag[f"{k}_per_year"] = per_year
        diag[f"n_tickers_{k}"] = float(n.any().sum())
    return frames, diag


@register_signal_provider("filing_size_change")
def filing_size_change(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    tickers, filings = _load(panel, refresh)
    frame, ev = size_change_frame(filings, panel.close.index, panel.close.columns)
    inside = ev[ev["session"] >= panel.close.index[0]] if len(ev) else ev
    scored = inside[inside["change"].notna()] if len(inside) else inside
    diag = {"n_10k": float(len(inside)),
            "n_scored": float(len(scored)),
            "n_tickers_scored": float(scored["ticker"].nunique()) if len(scored) else 0.0,
            "scored_per_year": _per_year(scored["session"]) if len(scored) else pd.Series(dtype=float),
            "pct_valid_member_days": float(frame.notna().where(panel.membership).sum().sum()
                                           / max(panel.membership.drop(columns=[MARKET], errors="ignore")
                                                 .sum().sum(), 1)),
            "change_median": float(scored["change"].median()) if len(scored) else float("nan")}
    return frame, diag
