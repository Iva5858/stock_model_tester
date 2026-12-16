"""Kalshi prediction-market data: series, markets and daily candlesticks
(prediction-market experiments, docs/research/PREREGISTRATION_pm1.md).

Public market data needs no API key. Base URL
``https://api.elections.kalshi.com/trade-api/v2``:

- ``/series?category=X`` and ``/series/{series}``: series metadata, including
  ``fee_type`` (``quadratic`` or ``quadratic_with_maker_fees``) and
  ``fee_multiplier``.
- ``/markets?series_ticker=X`` (live: open, closed and recently settled) and
  ``/historical/markets?series_ticker=X`` (settled before the cutoff that
  ``/historical/cutoff`` returns, about 2026-10-17 when written). Both page
  with ``cursor``; a market appears in only one of them.
- Daily candlesticks: ``/series/{series}/markets/{ticker}/candlesticks`` for
  live markets and ``/historical/markets/{ticker}/candlesticks`` for
  historical ones; at most 5,000 periods a request. The live endpoint names
  fields ``close_dollars`` / ``volume_fp``, the historical one ``close`` /
  ``volume``; both are parsed.

Candle dates: a daily candle ends at midnight US/Eastern (04:00 or 05:00
UTC). Its ``date`` is the Eastern calendar day it covers, so its close is
known only after that day's 16:00 ET stock close. Callers align it to the
first stock session strictly after ``date`` (see experiments/provider_kalshi.py).

Old markets keep their pre-2024 tickers (``FED-22JULY-T2.25``) but are listed
under today's ``KX`` series (``KXFED``).

Caching: parquet under ``data/cache/kalshi/`` (ignored by git), one file per
series for markets and one for candles. A refresh re-downloads market lists
and the candles of markets that were not finalized in the cache; finalized
markets never change and are not fetched again. Long candle downloads save
progress to ``candles_<series>.partial.parquet`` and resume from it.

Network: the generic User-Agent from ``_http.py``, at most ``MAX_RPS``
requests a second (Kalshi documents about 20 a second for the lowest
authenticated tier and does not publish the unauthenticated limit; 8 a second
already drew occasional 429s), with
exponential backoff on HTTP 429 and 5xx.

``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

import pandas as pd

from ._http import USER_AGENT
from .base_loader import BaseLoader, register_loader

logger = logging.getLogger(__name__)

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
CACHE_DIR = Path(__file__).parent / "cache" / "kalshi"
MAX_RPS = 5.0
ET = "America/New_York"

# Series needed by the pre-registered candidate rules (PREREGISTRATION_pm1.md).
SERIES = {
    "KXFED": "Fed funds rate (upper bound) after each FOMC meeting, ladder of 'above X%'",
    "KXFEDDECISION": "FOMC decision: cut / hold / hike by size",
    "KXCPI": "CPI month-over-month, ladder of 'above X%'",
    "KXCPIYOY": "CPI year-over-year, ladder",
    "KXCPICORE": "Core CPI month-over-month, ladder",
    "KXGDP": "Real GDP advance estimate, ladder",
    "KXPAYROLLS": "Nonfarm payrolls, ladder",
    "KXRECSSNBER": "NBER recession in a calendar year",
    "KXHIGHNY": "Daily high temperature, New York (Central Park)",
    "KXHIGHCHI": "Daily high temperature, Chicago (Midway)",
    "KXHIGHMIA": "Daily high temperature, Miami",
    "KXHIGHAUS": "Daily high temperature, Austin",
}

# Fee schedule. Kalshi: fee = ceil_to_cent(coef * multiplier * C * P * (1 - P)) for
# C contracts at price P (dollars); taker coef 0.07; makers pay 0.0175 only on series
# with fee_type "quadratic_with_maker_fees". Alpaca (event contracts through its
# Trading API): $0.02 per contract per side ($0.01 Kalshi + $0.01 Alpaca).
TAKER_COEF = 0.07
MAKER_COEF = 0.0175
ALPACA_FEE_PER_CONTRACT = 0.02

_last_request = [0.0]
_rate_lock = threading.Lock()


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _get(path: str, params: dict | None = None, retries: int = 6) -> dict:
    """GET ``BASE_URL + path`` as JSON at <= ``MAX_RPS``, retrying 429 / 5xx /
    network errors with exponential backoff. HTTP 404 raises FileNotFoundError."""
    import requests

    url = BASE_URL + path
    for attempt in range(retries):
        with _rate_lock:
            wait = 1.0 / MAX_RPS - (time.monotonic() - _last_request[0])
            if wait > 0:
                time.sleep(wait)
            _last_request[0] = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        except requests.RequestException as exc:
            logger.warning("Kalshi request failed (%s): %s", path, exc)
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            raise FileNotFoundError(url)
        if r.status_code == 429 or r.status_code >= 500:
            retry_after = r.headers.get("Retry-After")
            pause = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
            logger.warning("Kalshi %s -> HTTP %s, retrying in %.0fs", path, r.status_code, pause)
            time.sleep(pause)
            continue
        raise RuntimeError(f"Kalshi {path} -> HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError(f"Kalshi request kept failing: {path}")


def _paged(path: str, key: str, params: dict) -> list[dict]:
    out: list[dict] = []
    cursor = None
    while True:
        q = dict(params, limit=1000)
        if cursor:
            q["cursor"] = cursor
        page = _get(path, q)
        out.extend(page.get(key) or [])
        cursor = page.get("cursor")
        if not cursor:
            return out


# ── parsing (pure, tested with recorded fixtures) ───────────────────────────

def _num(d: dict | None, *keys: str) -> float:
    """First present key of ``d`` as float (Kalshi sends prices and counts as
    strings: "0.7300", "163.53"); NaN when none is present or it is null."""
    if not d:
        return float("nan")
    for k in keys:
        v = d.get(k)
        if v is not None and v != "":
            try:
                return float(str(v).rstrip("%"))
            except ValueError:
                return float("nan")
    return float("nan")


def parse_series(raw: list[dict]) -> pd.DataFrame:
    rows = [{"series": s.get("ticker"), "title": s.get("title"), "category": s.get("category"),
             "frequency": s.get("frequency"), "fee_type": s.get("fee_type"),
             "fee_multiplier": _num(s, "fee_multiplier")} for s in raw]
    cols = ["series", "title", "category", "frequency", "fee_type", "fee_multiplier"]
    return pd.DataFrame(rows, columns=cols)


MARKET_COLUMNS = ["ticker", "event_ticker", "series", "title", "yes_sub_title", "market_type",
                  "strike_type", "floor_strike", "cap_strike", "open_time", "close_time",
                  "expected_expiration_time", "settlement_ts", "status", "result",
                  "settlement_value", "expiration_value", "volume", "open_interest",
                  "last_price", "source"]


def parse_markets(raw: list[dict], series: str, source: str) -> pd.DataFrame:
    """One row per market. Times are UTC timestamps; prices in dollars;
    ``source`` is "historical" or "live" (which endpoint served it)."""
    rows = []
    for m in raw:
        rows.append({
            "ticker": m.get("ticker"), "event_ticker": m.get("event_ticker"), "series": series,
            "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"),
            "market_type": m.get("market_type"), "strike_type": m.get("strike_type"),
            "floor_strike": _num(m, "floor_strike"), "cap_strike": _num(m, "cap_strike"),
            "open_time": m.get("open_time"), "close_time": m.get("close_time"),
            "expected_expiration_time": m.get("expected_expiration_time"),
            "settlement_ts": m.get("settlement_ts"),
            "status": m.get("status"), "result": m.get("result") or None,
            "settlement_value": _num(m, "settlement_value_dollars", "settlement_value"),
            "expiration_value": m.get("expiration_value") or None,
            "volume": _num(m, "volume_fp", "volume"),
            "open_interest": _num(m, "open_interest_fp", "open_interest"),
            "last_price": _num(m, "last_price_dollars", "last_price"),
            "source": source,
        })
    df = pd.DataFrame(rows, columns=MARKET_COLUMNS)
    for c in ("open_time", "close_time", "expected_expiration_time", "settlement_ts"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    return df


CANDLE_COLUMNS = ["ticker", "end_ts", "date",
                  "yes_bid_open", "yes_bid_high", "yes_bid_low", "yes_bid_close",
                  "yes_ask_open", "yes_ask_high", "yes_ask_low", "yes_ask_close",
                  "price_open", "price_high", "price_low", "price_close", "price_mean",
                  "volume", "open_interest"]


def parse_candles(raw: dict | list, ticker: str) -> pd.DataFrame:
    """Daily candles of one market. ``date`` is the US/Eastern calendar day
    the candle covers (its end, midnight ET, minus one second). Prices are
    dollars; a price field is NaN when nothing traded."""
    items = (raw.get("candlesticks") or []) if isinstance(raw, dict) else raw
    rows = []
    for c in items:
        row = {"ticker": ticker, "end_ts": int(c["end_period_ts"])}
        for side in ("yes_bid", "yes_ask"):
            for f in ("open", "high", "low", "close"):
                row[f"{side}_{f}"] = _num(c.get(side), f"{f}_dollars", f)
        for f in ("open", "high", "low", "close", "mean"):
            row[f"price_{f}"] = _num(c.get("price"), f"{f}_dollars", f)
        row["volume"] = _num(c, "volume_fp", "volume")
        row["open_interest"] = _num(c, "open_interest_fp", "open_interest")
        rows.append(row)
    df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    end = pd.to_datetime(df["end_ts"].astype("int64"), unit="s", utc=True)
    df["end_ts"] = end
    df["date"] = (end - pd.Timedelta(seconds=1)).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    return df


# ── fees ─────────────────────────────────────────────────────────────────────

def kalshi_fee(price: float, contracts: int = 100, maker: bool = False,
               fee_type: str = "quadratic", multiplier: float = 1.0) -> float:
    """Kalshi trading fee in dollars for one order of ``contracts`` at ``price``:
    ceil to the cent of coef * multiplier * C * P * (1 - P). Makers pay only on
    ``quadratic_with_maker_fees`` series. No fee at settlement."""
    if maker and fee_type != "quadratic_with_maker_fees":
        return 0.0
    coef = MAKER_COEF if maker else TAKER_COEF
    raw = coef * multiplier * contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100, 9)) / 100.0


def fee_per_contract(price: float, maker: bool = False, fee_type: str = "quadratic",
                     multiplier: float = 1.0, contracts: int = 100) -> float:
    """Pre-registered cost per contract per side: the larger of Kalshi's fee
    (on a ``contracts``-lot order, rounding included) and Alpaca's $0.02."""
    k = kalshi_fee(price, contracts, maker, fee_type, multiplier) / contracts
    return max(k, ALPACA_FEE_PER_CONTRACT)


# ── download + cache ─────────────────────────────────────────────────────────

def historical_cutoff() -> pd.Timestamp:
    """Markets that settled before this time are served by /historical/."""
    return pd.Timestamp(_get("/historical/cutoff")["market_settled_ts"])


def load_series(categories: tuple[str, ...] = ("Economics", "Climate and Weather"),
                refresh: bool = False, cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Metadata (fees included) of every series in ``categories``."""
    path = Path(cache_dir) / "series.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    frames = [parse_series(_get("/series", {"category": c}).get("series") or []) for c in categories]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("series")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def load_markets(series: str, refresh: bool = False,
                 cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Every market of ``series`` (historical and live), one row per ticker."""
    path = Path(cache_dir) / f"markets_{series}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    hist = parse_markets(_paged("/historical/markets", "markets", {"series_ticker": series}),
                         series, "historical")
    live = parse_markets(_paged("/markets", "markets", {"series_ticker": series}), series, "live")
    df = (pd.concat([hist, live], ignore_index=True)
          .drop_duplicates("ticker", keep="last")
          .sort_values(["close_time", "ticker"]).reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    logger.info("Kalshi %s: %d markets (%d historical)", series, len(df), (df.source == "historical").sum())
    return df


def _fetch_candles(m: pd.Series, now: pd.Timestamp) -> pd.DataFrame:
    start = m["open_time"] if pd.notna(m["open_time"]) else m["close_time"] - pd.Timedelta(days=365)
    end = min(m["close_time"] + pd.Timedelta(days=1), now) if pd.notna(m["close_time"]) else now
    if pd.isna(start) or start >= end:
        return parse_candles({}, m["ticker"])
    if m["source"] == "historical":
        path = f"/historical/markets/{m['ticker']}/candlesticks"
    else:
        path = f"/series/{m['series']}/markets/{m['ticker']}/candlesticks"
    frames = []
    s = int(start.timestamp())
    e_all = int(end.timestamp())
    step = 4_999 * 86_400
    while s < e_all:
        e = min(s + step, e_all)
        try:
            raw = _get(path, {"start_ts": s, "end_ts": e, "period_interval": 1440})
        except FileNotFoundError:
            logger.warning("Kalshi candles missing for %s", m["ticker"])
            break
        frames.append(parse_candles(raw, m["ticker"]))
        s = e
    if not frames:
        return parse_candles({}, m["ticker"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "end_ts"])


def load_candles(series: str, refresh: bool = False, cache_dir: Path | str = CACHE_DIR,
                 markets: pd.DataFrame | None = None, checkpoint_every: int = 1000) -> pd.DataFrame:
    """Daily candles of every market of ``series``. Finalized markets already
    in the cache are never fetched again; others are re-fetched on refresh.
    Progress is saved every ``checkpoint_every`` markets to a ``.partial``
    file, which an interrupted download resumes from."""
    path = Path(cache_dir) / f"candles_{series}.parquet"
    partial = path.with_suffix(".partial.parquet")
    if path.exists() and not refresh and not partial.exists():
        return pd.read_parquet(path)
    if markets is None:
        markets = load_markets(series, refresh=refresh, cache_dir=cache_dir)
    final = set(markets.loc[markets["status"].isin(["finalized", "settled"]), "ticker"])
    done: set[str] = set()
    keep = []
    for f in (path, partial):
        if f.exists():
            prev = pd.read_parquet(f)
            ok = (set(prev["ticker"]) & final) - done
            keep.append(prev[prev["ticker"].isin(ok)])
            done |= ok
    todo = markets[~markets["ticker"].isin(done)]
    now = pd.Timestamp.now(tz="UTC")
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Kalshi %s: fetching candles for %d markets", series, len(todo))
    for i, (_, m) in enumerate(todo.iterrows(), 1):
        keep.append(_fetch_candles(m, now))
        if i % checkpoint_every == 0:
            pd.concat(keep, ignore_index=True).to_parquet(partial)
            logger.info("Kalshi %s: %d/%d markets", series, i, len(todo))
    df = pd.concat(keep, ignore_index=True) if keep else parse_candles({}, "")
    df = df.sort_values(["ticker", "end_ts"]).reset_index(drop=True)
    df.to_parquet(path)
    partial.unlink(missing_ok=True)
    return df


@register_loader("kalshi")
class KalshiLoader(BaseLoader):
    """Registry entry point. ``load(series="KXFED", kind="candles")`` returns
    the cached daily candles (``kind="markets"``: market metadata,
    ``kind="series"``: series metadata with fees). Not an OHLCV price loader."""

    def load(self, series: str = "KXFED", kind: str = "candles",  # type: ignore[override]
             refresh: bool = False, **kw) -> pd.DataFrame:
        if kind == "series":
            return load_series(refresh=refresh, **kw)
        if kind == "markets":
            return load_markets(series, refresh=refresh, **kw)
        if kind == "candles":
            return load_candles(series, refresh=refresh, **kw)
        raise ValueError(f"unknown kind '{kind}' (series, markets, candles)")
