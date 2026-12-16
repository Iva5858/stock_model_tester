"""Signal provider ``insider_buys``: opportunistic insider open-market purchases.

For each session *t* and stock, the value is the number of distinct
**opportunistic** insiders (officers or directors; pure 10% owners and
"other" relationships excluded) who made an open-market purchase (Form 4,
transaction code ``P``, acquired) with a **filing date** in the 3 calendar
months before *t*. A filing counts only from the first session *after* its
filing date, so the value at *t* uses only filings public before *t*.

Routine insiders (Cohen, Malloy & Pomorski 2012, "Decoding Inside
Information", Journal of Finance) are excluded: a purchase in calendar year
*y* is routine when the same insider bought shares of the same issuer in
one calendar month *m* in each of the years *y-1*, *y-2* and *y-3*, judged
only from filings made before the purchase's own filing date. Because the
data start in 2006, nobody can be classified routine before 2009.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import sec_insider

from .providers import register_signal_provider

SIGNAL_FORMS = ("4",)


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def _purchases(tx: pd.DataFrame) -> pd.DataFrame:
    return tx[(tx["trans_code"] == "P") & (tx["acq_disp"] == "A")
              & tx["trans_date"].notna() & tx["filing_date"].notna()]


def routine_flags(events: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """True for each row of ``events`` made by a routine insider.

    ``events`` and ``history`` need ``owner_cik``, ``issuer_cik``,
    ``trans_date`` and ``filing_date``. ``history`` is every known purchase
    (any form). A history purchase is used only if filed strictly before
    the event's filing date.
    """
    if events.empty:
        return pd.Series(False, index=events.index)
    keys = ["owner_cik", "issuer_cik"]
    h = history[keys].copy()
    h["year"] = history["trans_date"].dt.year.astype(int)
    h["month"] = history["trans_date"].dt.month.astype(int)
    h["fd"] = history["filing_date"]
    # first date each (insider, issuer, year, month) purchase became public
    h = h.groupby(keys + ["year", "month"], as_index=False)["fd"].min()
    # for target year y and month m: date all of y-1, y-2, y-3 are public
    q = None
    for k in (1, 2, 3):
        part = h.assign(year=h["year"] + k).rename(columns={"fd": f"fd{k}"})
        q = part if q is None else q.merge(part, on=keys + ["year", "month"], how="inner")
    if q is None or q.empty:
        return pd.Series(False, index=events.index)
    q["qualified"] = q[["fd1", "fd2", "fd3"]].max(axis=1)
    first = q.groupby(keys + ["year"])["qualified"].min().rename("routine_from")
    ev = events[keys].copy()
    ev["year"] = events["trans_date"].dt.year.astype(int)
    ev = ev.join(first, on=keys + ["year"])
    return (ev["routine_from"] < events["filing_date"]).fillna(False).astype(bool)


def opportunistic_events(tx: pd.DataFrame) -> pd.DataFrame:
    """Form 4 open-market purchases by non-routine officers or directors."""
    buys = _purchases(tx)
    ev = buys[buys["doc_type"].isin(SIGNAL_FORMS) & (buys["is_officer"] | buys["is_director"])]
    ev = ev.assign(routine=routine_flags(ev, buys))
    return ev


def count_active_insiders(events: pd.DataFrame, index: pd.DatetimeIndex, columns,
                          months: int = 3) -> pd.DataFrame:
    """Distinct insiders per (session, ticker) with a filing date *f* such
    that ``t - months < = f < t`` (calendar months). ``events`` needs
    ``ticker``, ``owner_cik`` and ``filing_date``."""
    cols = list(columns)
    out = np.zeros((len(index), len(cols)), dtype=np.int64)
    ev = events[events["ticker"].isin(cols)]
    if ev.empty or len(index) == 0:
        return pd.DataFrame(out, index=index, columns=cols)
    f = pd.to_datetime(ev["filing_date"]).values
    start = np.searchsorted(index.values, f, side="right")           # first session after f
    stop = pd.DatetimeIndex(f) + pd.DateOffset(months=months)
    end = np.searchsorted(index.values, stop.values, side="right")   # exclusive: sessions <= f + months
    iv = pd.DataFrame({"ticker": ev["ticker"].values, "owner": ev["owner_cik"].values,
                       "start": start, "end": end})
    iv = iv[iv["end"] > iv["start"]].sort_values(["ticker", "owner", "start"])
    if iv.empty:
        return pd.DataFrame(out, index=index, columns=cols)
    # merge overlapping intervals of the same insider so each counts once
    g = iv.groupby(["ticker", "owner"], sort=False)
    prev_end = g["end"].transform(lambda s: s.cummax().shift(1))
    block = (prev_end.isna() | (iv["start"] > prev_end)).cumsum()
    merged = iv.groupby(block).agg(ticker=("ticker", "first"), start=("start", "min"), end=("end", "max"))
    col_ix = pd.Index(cols).get_indexer(merged["ticker"])
    diff = np.zeros((len(index) + 1, len(cols)), dtype=np.int64)
    np.add.at(diff, (merged["start"].values, col_ix), 1)
    np.add.at(diff, (merged["end"].values, col_ix), -1)
    out = np.cumsum(diff[:-1], axis=0)
    return pd.DataFrame(out, index=index, columns=cols)


# ── provider ─────────────────────────────────────────────────────────────────

@register_signal_provider("insider_buys")
def insider_buys(panel, execution_lag: int = 1, months: int = 3, refresh: bool = False,
                 transactions: pd.DataFrame | None = None,
                 cik_tickers: pd.DataFrame | None = None, **kwargs):
    """date x ticker count of opportunistic insiders buying (see module doc).

    ``execution_lag`` is applied by the engine; the one-session filing lag
    here is separate and always on. ``transactions`` / ``cik_tickers`` can
    be passed to skip the SEC download (tests).
    """
    tx = transactions if transactions is not None else sec_insider.load_insider_transactions(refresh=refresh)
    ct = cik_tickers if cik_tickers is not None else sec_insider.load_cik_tickers(refresh=refresh)
    index, columns = panel.close.index, panel.close.columns
    allowed = {c for c in columns if c != "SPY"}

    ev = opportunistic_events(tx)
    ev = ev.assign(ticker=sec_insider.map_issuers(ev, ct, allowed))
    opp = ev[~ev["routine"]]
    signal = count_active_insiders(opp.dropna(subset=["ticker"]), index, columns, months=months)

    # diagnostics
    member = panel.membership.reindex(index=index, columns=columns).fillna(False).astype(bool)
    month_start = pd.Series(index.to_period("M"), index=index)
    first_days = month_start != month_start.shift(1)
    names = (signal.where(member) >= 1).sum(axis=1)[first_days]
    try:
        counts = sec_insider.filing_counts() if transactions is None else pd.DataFrame()
    except Exception:  # noqa: BLE001
        counts = pd.DataFrame()
    stock_cols = [c for c in columns if c != "SPY"]
    matched = set(ev["ticker"].dropna())
    diag = {
        "events_form4_officer_director_buys": float(len(ev)),
        "events_routine": float(ev["routine"].sum()),
        "events_matched_to_panel": float(ev["ticker"].notna().sum()),
        "share_panel_tickers_matched": float(len(matched & set(stock_cols)) / max(len(stock_cols), 1)),
        "avg_names_with_signal_per_month": float(names.mean()) if len(names) else 0.0,
        "names_with_signal_monthly": names,
        "opportunistic_events_per_year": opp.groupby(opp["filing_date"].dt.year).size(),
    }
    if not counts.empty:
        form4 = counts[counts["doc_type"].isin(["4", "4/A"])].groupby("year")["filings"].sum()
        diag["form4_filings_per_year"] = form4
    return signal, diag
