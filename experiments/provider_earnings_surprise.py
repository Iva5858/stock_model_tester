"""Signal providers for pre-registration v6 rows 3 and 4
(``docs/research/PREREGISTRATION_v6.md``).

* ``sue`` -> date x ticker standardised unexpected earnings (Bernard & Thomas
  1989; Livnat & Mendenhall 2006), seasonal-random-walk version:
  ``SUE_q = (EPS_q − EPS_{q−4}) / std(seasonal differences of quarters q−1..q−8)``,
  at least 4 of those 8 differences required. EPS are quarterly diluted EPS
  as first reported in 10-Q / 10-K XBRL (``data/sec_quarterly.py``), on one
  split basis. Only values filed on or before quarter *q*'s filing date enter
  its SUE. The SUE of the latest fiscal quarter is usable from the first
  session strictly after its filing date and becomes NaN 120 calendar days
  after that filing date.
* ``net_payout`` -> date x ticker net payout yield (Boudoukh, Michaely,
  Richardson & Roberts 2007): (dividends + repurchases − issuance proceeds)
  from the latest 10-K cash-flow statement, divided by the day's market cap.
  The 10-K values are usable from the first session after filing and dropped
  18 months after the filing date. Market cap is built exactly like the v4
  ``fundamentals`` provider (latest 10-K share count, split-robust, rolled
  forward with panel prices, $100M–$10T data-quality bounds).

Providers take ``(panel, execution_lag=1, **kw)`` and honour ``kw["refresh"]``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from data.sec_fundamentals import load_fundamentals, load_price_actions, point_in_time_records
from data.sec_quarterly import (eps_split_adjusted, load_annual_payout, load_quarterly_eps,
                                point_in_time_payout)
from experiments.cross_sectional import eligible_universe
from experiments.provider_fundamentals import (MAX_MCAP, MAX_STALE_MONTHS, MIN_MCAP, _available_from,
                                               filing_features)
from experiments.providers import register_signal_provider

logger = logging.getLogger(__name__)

SUE_STALE_DAYS = 120
SUE_WINDOW = 8
SUE_MIN_DIFFS = 4
MATCH_TOL_DAYS = 20      # fiscal quarter ends drift with 52/53-week years


# ── SUE (pure; unit tested) ──────────────────────────────────────────────────

def _value_at(ends: np.ndarray, vals: np.ndarray, target: pd.Timestamp) -> float:
    if len(ends) == 0:
        return np.nan
    gap = np.abs((ends - target.to_datetime64()) / np.timedelta64(1, "D"))
    i = int(np.argmin(gap))
    return float(vals[i]) if gap[i] <= MATCH_TOL_DAYS else np.nan


def sue_events(eps: pd.DataFrame) -> pd.DataFrame:
    """One row per quarter: period_end, filed, sue (NaN when history is short).

    ``eps`` needs ``period_end``, ``filed`` and ``eps_adj`` (one share basis).
    """
    cols = ["period_end", "filed", "sue"]
    if eps.empty:
        return pd.DataFrame(columns=cols)
    eps = eps.sort_values("period_end").reset_index(drop=True)
    ends = pd.to_datetime(eps["period_end"]).to_numpy()
    filed = pd.to_datetime(eps["filed"]).to_numpy()
    vals = eps["eps_adj"].to_numpy(dtype=float)
    out = []
    for i in range(len(eps)):
        known = filed <= filed[i]                     # only values public by this filing
        e, v = ends[known], vals[known]
        end = pd.Timestamp(ends[i])

        def diff(t: pd.Timestamp) -> float:
            return _value_at(e, v, t) - _value_at(e, v, t - pd.DateOffset(years=1))

        d_q = vals[i] - _value_at(e, v, end - pd.DateOffset(years=1))
        hist = np.array([diff(end - pd.DateOffset(months=3 * k)) for k in range(1, SUE_WINDOW + 1)])
        hist = hist[np.isfinite(hist)]
        sue = np.nan
        if np.isfinite(d_q) and len(hist) >= SUE_MIN_DIFFS:
            sd = float(np.std(hist, ddof=1))
            if sd > 0:
                sue = d_q / sd
        out.append({"period_end": end, "filed": pd.Timestamp(filed[i]), "sue": sue})
    return pd.DataFrame(out, columns=cols)


def _place_events(dates: pd.DatetimeIndex, ev: pd.DataFrame, value_col: str,
                  stale: pd.DateOffset | pd.Timedelta) -> pd.Series:
    """Daily point-in-time series of the latest fiscal period's value.

    Walks events in filing order; a filing about an older period than the
    current one is ignored. A newer period with a NaN value replaces an older
    valid one (the stock then has no current value). Values are usable from
    the first session strictly after ``filed`` and NaN once ``date > filed + stale``.
    """
    n = len(dates)
    res = pd.Series(np.nan, index=dates)
    if ev.empty:
        return res
    ev = ev.sort_values(["filed", "period_end"], kind="stable")
    keep, current = [], None
    for r in ev.itertuples():
        if current is not None and r.period_end < current - pd.Timedelta(days=10):
            continue
        current = r.period_end if current is None else max(current, r.period_end)
        keep.append(r.Index)
    ev = ev.loc[keep]
    pos = _available_from(dates, ev["filed"])
    ev = ev.assign(_pos=pos)
    ev = ev[ev["_pos"] < n].groupby("_pos").last()   # same first session: latest filing wins
    if ev.empty:
        return res
    mark = pd.Series(np.nan, index=dates)
    mark.iloc[ev.index.to_numpy()] = np.arange(len(ev), dtype=float)
    mark = mark.ffill()
    ok = mark.notna().to_numpy()
    idx = mark.fillna(0).astype(int).to_numpy()
    v = np.where(ok, ev[value_col].to_numpy(dtype=float)[idx], np.nan)
    f = pd.to_datetime(ev["filed"]).to_numpy()[idx]
    limit = pd.DatetimeIndex(f) + stale
    fresh = ok & (dates.values <= limit.values)
    return pd.Series(np.where(fresh, v, np.nan), index=dates)


def build_sue_frame(dates: pd.DatetimeIndex, columns, eps_records: pd.DataFrame,
                    splits: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(np.nan, index=dates, columns=list(columns))
    if eps_records.empty:
        return frame
    for t, rec in eps_records.groupby("ticker"):
        if t not in frame.columns:
            continue
        sp = splits[t] if t in splits.columns else None
        ev = sue_events(eps_split_adjusted(rec, sp))
        frame[t] = _place_events(dates, ev, "sue", pd.Timedelta(days=SUE_STALE_DAYS)).to_numpy()
    return frame


# ── Net payout yield ─────────────────────────────────────────────────────────

def market_cap_series(dates: pd.DatetimeIndex, fund_records: pd.DataFrame, adj_close: pd.Series,
                      close_unadj: pd.Series | None, splits: pd.Series | None,
                      max_stale_months: int = MAX_STALE_MONTHS) -> pd.Series:
    """Daily market cap exactly as ``provider_fundamentals.daily_features`` builds it."""
    n = len(dates)
    out = pd.Series(np.nan, index=dates)
    if fund_records.empty:
        return out
    pit = point_in_time_records(fund_records.drop(columns=[c for c in ("ticker", "cik") if c in fund_records]))
    feats = filing_features(pit, splits)
    if feats.empty:
        return out
    f = feats.assign(_pos=_available_from(dates, feats["filed"]))
    f = f[f["_pos"] < n].groupby("_pos").last()
    if f.empty:
        return out
    adj = adj_close.reindex(dates).ffill()
    unadj = close_unadj.reindex(dates).ffill() if close_unadj is not None else pd.Series(np.nan, index=dates)
    k = f["shares_now_basis"].to_numpy() * unadj.iloc[f.index].to_numpy() / adj.iloc[f.index].to_numpy()
    mcap_ref = k * adj.iloc[f.index].to_numpy()
    k = np.where(np.isfinite(k) & (mcap_ref >= MIN_MCAP) & (mcap_ref <= MAX_MCAP), k, np.nan)
    ev = pd.DataFrame({"k": k, "filed": pd.to_datetime(f["filed"]).to_numpy()}, index=dates[f.index.to_numpy()])
    daily = ev.reindex(dates).ffill()
    fresh = dates.values <= (daily["filed"] + pd.DateOffset(months=max_stale_months)).values
    return (daily["k"] * adj).where(fresh)


def build_payout_frames(dates: pd.DatetimeIndex, columns, payout_records: pd.DataFrame,
                        fund_records: pd.DataFrame, adj_close: pd.DataFrame,
                        close_unadj: pd.DataFrame, splits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``net_payout`` (dollars), ``market_cap`` and ``payout_yield`` frames."""
    cols = list(columns)
    payout = pd.DataFrame(np.nan, index=dates, columns=cols)
    mcap = pd.DataFrame(np.nan, index=dates, columns=cols)
    stale = pd.DateOffset(months=MAX_STALE_MONTHS)
    if not payout_records.empty:
        for t, rec in payout_records.groupby("ticker"):
            if t in payout.columns:
                pit = point_in_time_payout(rec.drop(columns=[c for c in ("ticker", "cik") if c in rec]))
                payout[t] = _place_events(dates, pit, "net_payout", stale).to_numpy()
    if not fund_records.empty:
        for t, rec in fund_records.groupby("ticker"):
            if t in mcap.columns:
                mcap[t] = market_cap_series(dates, rec, adj_close[t],
                                            close_unadj[t] if t in close_unadj.columns else None,
                                            splits[t] if t in splits.columns else None).to_numpy()
    yld = payout / mcap.where(mcap > 0)
    return {"net_payout": payout, "market_cap": mcap, "payout_yield": yld}


# ── Providers ────────────────────────────────────────────────────────────────

def _coverage(frame: pd.DataFrame, valid: pd.DataFrame) -> pd.Series:
    have = frame.notna() & valid
    yr = valid.index.year
    return (have.groupby(yr).sum().sum(axis=1)
            / valid.groupby(yr).sum().sum(axis=1).replace(0, np.nan)).rename("coverage")


@register_signal_provider("sue")
def sue(panel, execution_lag: int = 1, **kw) -> tuple[pd.DataFrame, dict]:
    """Date x ticker SUE of each stock's latest fiscal quarter (NaN if stale/short)."""
    refresh = kw.get("refresh", False)
    c = panel.close
    tickers = [t for t in c.columns if t != "SPY"]
    eps = load_quarterly_eps(tickers, refresh=refresh)
    _, splits = load_price_actions(tickers, refresh=refresh)
    frame = build_sue_frame(c.index, c.columns, eps, splits)
    valid = eligible_universe(panel)
    diag = {"coverage_by_year": _coverage(frame, valid),
            "tickers_with_eps": float(eps["ticker"].nunique()) if not eps.empty else 0.0,
            "median_abs_sue": float(np.nanmedian(np.abs(frame.where(valid).to_numpy())))
            if frame.where(valid).notna().any().any() else float("nan")}
    return frame, diag


@register_signal_provider("net_payout")
def net_payout(panel, execution_lag: int = 1, **kw) -> tuple[pd.DataFrame, dict]:
    """Date x ticker net payout yield (latest 10-K net payout / market cap)."""
    refresh = kw.get("refresh", False)
    c = panel.close
    tickers = [t for t in c.columns if t != "SPY"]
    pay = load_annual_payout(tickers, refresh=refresh)
    fund = load_fundamentals(tickers, refresh=refresh)
    close_unadj, splits = load_price_actions(tickers, refresh=refresh)
    frames = build_payout_frames(c.index, c.columns, pay, fund, c, close_unadj, splits)
    valid = eligible_universe(panel)
    diag = {"coverage_by_year": _coverage(frames["payout_yield"], valid),
            "payout_coverage_by_year": _coverage(frames["net_payout"], valid),
            "tickers_with_payout": float(pay["ticker"].nunique()) if not pay.empty else 0.0}
    return frames["payout_yield"], diag
