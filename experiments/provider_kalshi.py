"""Signal providers from Kalshi prediction-market odds (experiment B of
docs/research/PREREGISTRATION_pm1.md).

- ``kalshi_fed``: from the ``KXFED`` ladders ("upper bound of the fed funds
  target above X% after meeting M"), per stock session:
  ``current_upper`` (the target upper bound set at the last settled meeting),
  for the next meeting (k=1) ``p_cut1``, ``p_hike1``, ``exp_change1_bp`` and
  ``days_to_meeting1``, and for the third upcoming meeting (k=3, about four
  to six months ahead) ``exp_change3_bp``: the expected upper bound after it
  minus ``current_upper``, in basis points, ``exp_rate3`` (that expected
  rate itself) and ``rev3_bp``: the change, in basis points, of the expected
  rate after that same meeting over the last 7 calendar days (a fixed
  meeting, so a meeting roll never shows up as a revision).
- ``kalshi_recession``: ``p_recession`` = the implied probability of the
  ``KXRECSSNBER`` market about the current calendar year (year from the
  ticker suffix; these markets close the following January).

Prices: the implied probability of a market on a day is the mid of its
closing YES bid and ask, kept only when the spread is at most
``MAX_SPREAD`` (wider quotes are NaN, never a stale trade price). Within one
ladder the "above X" probabilities are made non-increasing in X by isotonic
regression before any statistic is computed.

Point in time: a daily candle covers one US/Eastern calendar day *d* and ends
at midnight after it, so its close is first known after the 16:00 ET stock
close of *d*. It becomes usable at the close of the first panel session
strictly after *d* (the same one-session lag as ``align_lagged``); with
``execution_lag=1`` it is traded one session later. Weekend and holiday
candles land on the next session (the latest one wins). The current upper
bound is known once every market of the last closed meeting has settled
before the candle ends; between a meeting's close and its settlement (and
before the first meeting in the data) the signals measured against it
(``current_upper``, odds, expected changes) are NaN. A meeting
counts as "upcoming" while its markets have not closed by the candle's end.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from data.kalshi import load_candles, load_markets
from experiments.providers import register_signal_provider

MAX_SPREAD = 0.10
STEP = 0.25            # fed funds target moves in 25 bp steps
FFILL_DAYS = 3         # a market's last mid is carried over at most this many candle days
TAIL_MASS = 0.10       # a ladder is complete when at most this much mass is outside it or in a gap
REVISION_DAYS = 7      # rev3_bp: change over this many calendar days (about five sessions)

_STRIKE = re.compile(r"-T(\d+(?:\.\d+)?)$")


# ── pure math ────────────────────────────────────────────────────────────────

def mid_probability(bid, ask, max_spread: float = MAX_SPREAD):
    """Mid of YES bid and ask as the implied probability; NaN when a quote is
    missing, crossed, or the spread exceeds ``max_spread``."""
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    ok = (np.isfinite(bid) & np.isfinite(ask) & (bid >= 0) & (ask <= 1)
          & (ask >= bid) & (ask - bid <= max_spread + 1e-12))
    return np.where(ok, (bid + ask) / 2.0, np.nan)


def isotonic_decreasing(p) -> np.ndarray:
    """Least-squares non-increasing fit (pool adjacent violators), clipped to [0, 1]."""
    y = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    blocks: list[list[float]] = []          # [mean, weight]
    for v in y:
        blocks.append([v, 1.0])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2 = blocks.pop()
            m1, w1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2])
    return np.concatenate([np.full(int(w), m) for m, w in blocks]) if blocks else y


def ladder_stats(strikes, above, current: float, step: float = STEP) -> dict:
    """Statistics of one "above X" ladder of a meeting.

    ``above[i]`` = P(rate after the meeting > ``strikes[i]``). The outcome is
    on a ``step`` grid: mass between consecutive strikes sits on the upper
    one, mass below the lowest strike on that strike, mass above the highest
    on highest + step. ``exp_rate`` needs a complete ladder: P(> lowest) >=
    0.9, P(> highest) <= 0.1, and no gap wider than ``step`` between quoted
    strikes holding more than 0.1 of the mass. Returns ``exp_rate``, ``exp_change_bp`` (vs
    ``current``), ``p_cut`` = 1 - P(> current - step) and ``p_hike`` =
    P(> current); NaN where the ladder does not cover the needed strike
    (except at the zero lower bound, where a cut is impossible).
    """
    x = np.asarray(strikes, dtype=float)
    s = np.asarray(above, dtype=float)
    keep = np.isfinite(x) & np.isfinite(s)
    x, s = x[keep], s[keep]
    out = {"exp_rate": np.nan, "exp_change_bp": np.nan, "p_cut": np.nan, "p_hike": np.nan}
    if len(x) == 0:
        return out
    order = np.argsort(x)
    x, s = x[order], isotonic_decreasing(s[order])
    gaps = np.diff(x) > step + 1e-9
    complete = s[0] >= 1 - TAIL_MASS and s[-1] <= TAIL_MASS and not (
        gaps & (s[:-1] - s[1:] > TAIL_MASS)).any()
    if complete:
        exp = x[0] * (1 - s[0]) + (x[1:] * (s[:-1] - s[1:])).sum() + (x[-1] + step) * s[-1]
        out["exp_rate"] = float(exp)

    def at(k):
        hit = np.isclose(x, k)
        return float(s[hit][0]) if hit.any() else np.nan

    if np.isfinite(current):
        out["exp_change_bp"] = (out["exp_rate"] - current) * 100.0
        out["p_hike"] = at(current)
        out["p_cut"] = 0.0 if current - step <= 1e-9 else 1.0 - at(current - step)
    return out


def settled_rate(strikes, results) -> float:
    """The upper bound set at a settled meeting, from its ladder results:
    the lowest strike that settled "no" when the strike one step below
    settled "yes" (or is the lowest listed strike); NaN if ambiguous."""
    x = np.asarray(strikes, dtype=float)
    r = np.asarray(results, dtype=object)
    order = np.argsort(x)
    x, r = x[order], r[order]
    no = x[r == "no"]
    yes = x[r == "yes"]
    if len(no) == 0:
        return np.nan
    lo = no.min()
    if len(yes) and yes.max() > lo:
        return np.nan                               # inconsistent ladder
    if len(yes) == 0:
        return float(lo) if lo - STEP <= 1e-9 else np.nan
    return float(lo) if np.isclose(yes.max() + STEP, lo) else np.nan


def align_daily(values: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows dated by Eastern calendar day *d* -> the first session of ``index``
    strictly after *d*; the latest day wins when several map to one session.
    Sessions with no new candle day carry the previous row (the odds have not
    changed as far as anyone can know)."""
    out = pd.DataFrame(np.nan, index=index, columns=values.columns, dtype=float)
    v = values.sort_index()
    if v.empty or len(index) == 0:
        return out
    pos = index.searchsorted(pd.DatetimeIndex(v.index), side="right")
    keep = pos < len(index)
    mapped = v[keep].copy()
    mapped.index = pos[keep]
    mapped = mapped[~mapped.index.duplicated(keep="last")]
    out.iloc[mapped.index.to_numpy()] = mapped.to_numpy(dtype=float)
    return out.ffill()


# ── Fed ladder signals ───────────────────────────────────────────────────────

def _strike(row) -> float:
    if pd.notna(row["floor_strike"]):
        return float(row["floor_strike"])
    m = _STRIKE.search(row["ticker"])
    return float(m.group(1)) if m else np.nan


def daily_mids(candles: pd.DataFrame, ffill_days: int = FFILL_DAYS) -> pd.DataFrame:
    """Candle-day x market matrix of implied probabilities (mids), each
    market's value carried forward at most ``ffill_days`` days."""
    c = candles.copy()
    c["p"] = mid_probability(c["yes_bid_close"], c["yes_ask_close"])
    wide = c.pivot_table(index="date", columns="ticker", values="p", aggfunc="last")
    if wide.empty:
        return wide
    days = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    return wide.reindex(days).ffill(limit=ffill_days)


def fed_daily(markets: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """Per Eastern calendar day: the Fed signals of the module docstring."""
    m = markets.copy()
    m["strike"] = m.apply(_strike, axis=1)
    m = m[np.isfinite(m["strike"]) & m["strike_type"].fillna("greater").eq("greater")]
    ev = m.groupby("event_ticker").agg(close=("close_time", "min"), settled=("settlement_ts", "max"))
    ev["rate"] = [settled_rate(g["strike"], g["result"]) if g["result"].notna().all() else np.nan
                  for _, g in m.groupby("event_ticker")]
    ev = ev.sort_values("close")
    mids = daily_mids(candles[candles["ticker"].isin(m["ticker"])])
    strike_of = m.set_index("ticker")["strike"]
    event_of = m.set_index("ticker")["event_ticker"]
    rows = {}
    exp_rate: dict[tuple[pd.Timestamp, str], float] = {}     # (day, meeting) -> expected rate
    for day, probs in mids.iterrows():
        day = pd.Timestamp(day)
        end = (day + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        closed = ev[ev["close"] < end]
        # a meeting that has closed but not yet settled (or settled ambiguously)
        # leaves the current target unknown: no signal that day
        known = closed["settled"].lt(end).all() and closed["rate"].notna().all()
        current = float(closed["rate"].iloc[-1]) if len(closed) and known else np.nan
        upcoming = ev[ev["close"] > end].index.tolist()
        probs = probs.dropna()
        stats = {}
        for e in upcoming:
            p = probs[[t for t in probs.index if event_of.get(t) == e]]
            if len(p):
                stats[e] = ladder_stats(strike_of[p.index].to_numpy(), p.to_numpy(), current)
                exp_rate[(day, e)] = stats[e]["exp_rate"]
        rec = {"current_upper": current}
        nan = {"exp_change_bp": np.nan, "p_cut": np.nan, "p_hike": np.nan, "exp_rate": np.nan}
        m1 = upcoming[0] if len(upcoming) >= 1 else None
        m3 = upcoming[2] if len(upcoming) >= 3 else None
        s1, s3 = stats.get(m1, nan), stats.get(m3, nan)
        rec.update(p_cut1=s1["p_cut"], p_hike1=s1["p_hike"], exp_change1_bp=s1["exp_change_bp"],
                   days_to_meeting1=float((ev.loc[m1, "close"] - end).total_seconds() / 86400.0)
                   if m1 in stats else np.nan,
                   exp_change3_bp=s3["exp_change_bp"], exp_rate3=s3["exp_rate"])
        # revision of the expected rate after that same third meeting over 7 days
        before = exp_rate.get((day - pd.Timedelta(days=REVISION_DAYS), m3), np.nan)
        rec["rev3_bp"] = (s3["exp_rate"] - before) * 100.0
        rows[day] = rec
    cols = ["current_upper", "p_cut1", "p_hike1", "exp_change1_bp", "days_to_meeting1",
            "exp_change3_bp", "exp_rate3", "rev3_bp"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).sort_index()


@register_signal_provider("kalshi_fed")
def kalshi_fed(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    markets = load_markets("KXFED", refresh=refresh)
    candles = load_candles("KXFED", refresh=refresh, markets=markets)
    daily = fed_daily(markets, candles)
    out = align_daily(daily, panel.close.index)
    first = out["p_cut1"].first_valid_index()
    return out, {"kalshi_fed_first_day_year": float(daily.index[0].year) if len(daily) else float("nan"),
                 "kalshi_fed_first_usable_year": float(first.year) if first is not None else float("nan"),
                 "kalshi_fed_coverage": float(out["p_cut1"].notna().mean()) if len(out) else 0.0}


# ── recession odds ───────────────────────────────────────────────────────────

def _market_year(ticker: str) -> float:
    """Calendar year a recession market is about, from its ticker suffix
    (``RECSSNBER-23`` -> 2023). Not its close: these close the next January."""
    m = re.search(r"-(\d{2})$", ticker)
    return float(2000 + int(m.group(1))) if m else np.nan


def recession_daily(markets: pd.DataFrame, candles: pd.DataFrame) -> pd.Series:
    """Per Eastern calendar day: implied probability of the market about that
    day's calendar year (the one with the most volume if several are)."""
    m = markets.copy()
    m["year"] = m["ticker"].map(_market_year)
    m = m[m["year"].notna()].sort_values(["year", "volume"]).drop_duplicates("year", keep="last")
    mids = daily_mids(candles[candles["ticker"].isin(m["ticker"])])
    by_year = m.set_index("year")["ticker"]
    vals = {}
    for day, probs in mids.iterrows():
        t = by_year.get(pd.Timestamp(day).year)
        vals[pd.Timestamp(day)] = float(probs.get(t, np.nan)) if t is not None else np.nan
    return pd.Series(vals, name="p_recession", dtype=float).sort_index()


@register_signal_provider("kalshi_recession")
def kalshi_recession(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    markets = load_markets("KXRECSSNBER", refresh=refresh)
    candles = load_candles("KXRECSSNBER", refresh=refresh, markets=markets)
    daily = recession_daily(markets, candles).to_frame()
    out = align_daily(daily, panel.close.index)["p_recession"]
    first = out.first_valid_index()
    return out, {"kalshi_recession_first_usable_year": float(first.year) if first is not None else float("nan"),
                 "kalshi_recession_coverage": float(out.notna().mean()) if len(out) else 0.0}
