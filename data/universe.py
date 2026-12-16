"""Investable universes, registered by name.

``@register_universe("name")`` registers a function ``(start, end, refresh)
-> PricePanel``. Adding a universe is one function and one decorator.

Survivorship bias
-----------------
``sp500`` uses today's constituents. A stock only enters the universe on
its "Date added" to the index, which stops the backtest from buying a
company before the index committee had picked it. Companies that left the
index (bankruptcies, takeovers, demotions) are still missing, and free data
for most of them no longer exists. Long-only results on this universe are
therefore biased upward; long-short and market-timing results much less so.
``sp500_pit`` fixes the membership half of the problem: point-in-time
constituents since 1996, removed names included while they were members.
Free prices for most delisted companies do not exist, so those stay
missing (coverage is reported); a paid source with delisted history
(Norgate, EODHD, Sharadar, CRSP) would close the rest.
``sector_etfs`` and ``spy`` have no survivorship bias: every fund listed
has traded continuously since 1998 / 1993. ``sp500_etfs`` is ``sp500_pit``
plus SPY and the 11 sector ETFs (the news strategies' universe).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from .panel import PricePanel, clean_prices, load_ohlcv, load_risk_free

_UNIVERSE_REGISTRY: dict[str, Callable[..., PricePanel]] = {}
UNIVERSE_DIR = Path(__file__).parent / "universes"


def register_universe(name: str):
    def decorator(fn):
        _UNIVERSE_REGISTRY[name] = fn
        return fn
    return decorator


def get_universe(name: str, start: str = "2000-01-01", end: str | None = None,
                 refresh: bool = False) -> PricePanel:
    if name not in _UNIVERSE_REGISTRY:
        raise ValueError(f"Unknown universe '{name}'. Registered: {list(_UNIVERSE_REGISTRY)}")
    return _UNIVERSE_REGISTRY[name](start=start, end=end, refresh=refresh)


def list_universes() -> list[str]:
    return sorted(_UNIVERSE_REGISTRY)


def latest_snapshot(prefix: str = "sp500_snapshot_") -> Path:
    snaps = sorted(UNIVERSE_DIR.glob(f"{prefix}*.csv"))
    if not snaps:
        raise FileNotFoundError(f"No universe snapshot matching {prefix}*.csv in {UNIVERSE_DIR}")
    return snaps[-1]


def _build(name: str, tickers: list[str], sectors: dict[str, str], start: str,
           end: str | None, refresh: bool, added: dict[str, pd.Timestamp] | None = None,
           ) -> PricePanel:
    frames = clean_prices(load_ohlcv(tickers, start=start, end=end, refresh=refresh))
    close = frames["close"]
    has_price = close.notna()
    if added:
        added_s = pd.Series({t: added.get(t, pd.Timestamp("1900-01-01")) for t in close.columns})
        in_index = pd.DataFrame(close.index.values[:, None] >= added_s.values[None, :],
                                index=close.index, columns=close.columns)
        membership = has_price & in_index
    else:
        membership = has_price
    rf = load_risk_free(start=start, end=end, refresh=refresh).reindex(close.index).ffill().fillna(0.0)
    return PricePanel(open=frames["open"], high=frames["high"], low=frames["low"],
                      close=close, volume=frames["volume"], membership=membership,
                      sectors=sectors, rf_daily=rf, name=name)


@register_universe("sp500")
def sp500(start: str = "2000-01-01", end: str | None = None, refresh: bool = False) -> PricePanel:
    snap = pd.read_csv(latest_snapshot(), parse_dates=["date_added"])
    tickers = snap["ticker"].tolist() + ["SPY"]
    sectors = dict(zip(snap["ticker"], snap["sector"]))
    sectors["SPY"] = "Index"
    added = dict(zip(snap["ticker"], snap["date_added"]))
    panel = _build("sp500", tickers, sectors, start, end, refresh, added=added)
    # SPY is in the panel only as the market proxy; it is never a member.
    if "SPY" in panel.membership.columns:
        panel.membership["SPY"] = False
    return panel


def pit_membership_intervals() -> pd.DataFrame:
    """S&P 500 membership stints: ticker (Yahoo format), start, end (exclusive; NaT = current).

    Source: github.com/fja05680/sp500 (``sp500_ticker_start_end.csv``),
    derived from Clenow's historical constituents (1996-2019) plus index
    changes since. Saved in ``data/universes/`` so runs are reproducible.
    """
    iv = pd.read_csv(UNIVERSE_DIR / "sp500_history_intervals.csv", parse_dates=["start_date", "end_date"])
    iv["ticker"] = iv["ticker"].str.replace(".", "-", regex=False)
    return iv.rename(columns={"start_date": "start", "end_date": "end"})


def _pit_mask(index: pd.DatetimeIndex, columns: pd.Index, iv: pd.DataFrame,
              first_price: pd.Series, reuse_tolerance_days: int = 30,
              price_floor: pd.Timestamp = pd.Timestamp("2000-01-01")) -> tuple[pd.DataFrame, dict]:
    """Daily membership from stints. A stint is dropped when the ticker's price
    history starts well after the stint began: the symbol then most likely
    belongs to a later company that reused it (e.g. a 1996 'AAL' is not
    today's American Airlines). ``price_floor`` is the earliest date the
    price cache is guaranteed to cover; a series starting there says
    nothing about reuse."""
    mask = pd.DataFrame(False, index=index, columns=columns)
    all_members = pd.Series(0, index=index)
    dropped_reuse, no_price = [], []
    data_start = iv["start"].min()
    for r in iv.itertuples(index=False):
        end = r.end if pd.notna(r.end) else index[-1] + pd.Timedelta(days=1)
        all_members += ((index >= r.start) & (index < end)).astype(int)
        if r.ticker not in columns or pd.isna(first_price.get(r.ticker)):
            no_price.append(r.ticker)
            continue
        fp = first_price[r.ticker]
        ref = max(r.start, price_floor)
        if r.start > data_start and fp > ref + pd.Timedelta(days=reuse_tolerance_days):
            if pd.isna(r.end) or fp >= r.end:
                dropped_reuse.append(r.ticker)
                continue
        mask.loc[(index >= r.start) & (index < end), r.ticker] = True
    return mask, {"stints_without_price": len(no_price), "stints_dropped_reuse": dropped_reuse,
                  "all_members": all_members}


@register_universe("sp500_pit")
def sp500_pit(start: str = "2000-01-01", end: str | None = None, refresh: bool = False) -> PricePanel:
    """Point-in-time S&P 500: on each date, the stocks that were in the index then.

    Fixes the main survivorship problem of ``sp500``: names that later left
    the index (demotions, takeovers, failures) are included while they were
    members, and every name drops out on its removal date. What it cannot
    fix: Yahoo keeps no prices for most delisted companies (about 590 of
    760 removed stints), so those are absent. The returned panel's
    ``coverage`` and ``coverage_info`` attributes report the share of members priced.
    """
    iv = pit_membership_intervals()
    snap = pd.read_csv(latest_snapshot(), parse_dates=["date_added"])
    sectors = dict(zip(snap["ticker"], snap["sector"]))
    removed = UNIVERSE_DIR / "sp500_removed_sectors.csv"
    if removed.exists():
        rs = pd.read_csv(removed)
        sectors.update({t: s for t, s in zip(rs["ticker"], rs["sector"]) if t not in sectors})
    tickers = sorted(set(iv["ticker"]) | set(snap["ticker"])) + ["SPY"]
    frames = clean_prices(load_ohlcv(tickers, start="1996-01-01", end=end, refresh=refresh))
    close_all = frames["close"]
    first_price = close_all.apply(lambda s: s.first_valid_index())
    frames = {f: df.loc[start:end] if end else df.loc[start:] for f, df in frames.items()}
    close = frames["close"]
    mask, info = _pit_mask(close.index, close.columns, iv, first_price)
    membership = mask & close.notna()
    keep = [c for c in close.columns if membership[c].any() or c == "SPY"]
    frames = {f: df[keep] for f, df in frames.items()}
    membership = membership[keep]
    membership["SPY"] = False
    sectors = {t: sectors.get(t, "Unknown") for t in keep}
    sectors["SPY"] = "Index"
    rf = load_risk_free(start=start, end=end, refresh=refresh).reindex(close.index).ffill().fillna(0.0)
    panel = PricePanel(open=frames["open"], high=frames["high"], low=frames["low"], close=frames["close"],
                       volume=frames["volume"], membership=membership, sectors=sectors, rf_daily=rf,
                       name="sp500_pit")
    n_members = info.pop("all_members")
    panel.coverage = (membership.sum(axis=1) / n_members.where(n_members > 0)).rename("coverage")
    panel.coverage_info = info
    return panel


SECTOR_ETFS = {
    "XLB": "Materials", "XLE": "Energy", "XLF": "Financials", "XLI": "Industrials",
    "XLK": "Information Technology", "XLP": "Consumer Staples", "XLU": "Utilities",
    "XLV": "Health Care", "XLY": "Consumer Discretionary",
}


@register_universe("sector_etfs")
def sector_etfs(start: str = "2000-01-01", end: str | None = None, refresh: bool = False) -> PricePanel:
    sectors = dict(SECTOR_ETFS)
    sectors["SPY"] = "Index"
    panel = _build("sector_etfs", list(SECTOR_ETFS) + ["SPY"], sectors, start, end, refresh)
    panel.membership["SPY"] = False
    return panel


@register_universe("spy")
def spy(start: str = "2000-01-01", end: str | None = None, refresh: bool = False) -> PricePanel:
    return _build("spy", ["SPY"], {"SPY": "Index"}, start, end, refresh)


ALL_SECTOR_ETFS = {**SECTOR_ETFS, "XLC": "Communication Services", "XLRE": "Real Estate"}


@register_universe("sp500_etfs")
def sp500_etfs(start: str = "2000-01-01", end: str | None = None, refresh: bool = False) -> PricePanel:
    """Point-in-time S&P 500 stocks plus SPY and the 11 SPDR sector ETFs.

    For strategies that mix single stocks, sectors and the index (the
    news-research strategy). ``membership`` is True only for index stocks;
    the ETFs are always tradable but never "members" (XLC and XLRE start in
    2018 and 2015).
    """
    stocks = sp500_pit(start=start, end=end, refresh=refresh)
    etfs = _build("all_sector_etfs", list(ALL_SECTOR_ETFS), dict(ALL_SECTOR_ETFS), start, end, refresh)
    idx = stocks.close.index
    extra = [c for c in etfs.close.columns if c not in stocks.close.columns]

    def join(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([a, b[extra].reindex(idx)], axis=1)

    membership = pd.concat([stocks.membership,
                            pd.DataFrame(False, index=idx, columns=extra)], axis=1)
    panel = PricePanel(open=join(stocks.open, etfs.open), high=join(stocks.high, etfs.high),
                       low=join(stocks.low, etfs.low), close=join(stocks.close, etfs.close),
                       volume=join(stocks.volume, etfs.volume), membership=membership,
                       sectors={**stocks.sectors, **{t: ALL_SECTOR_ETFS[t] for t in extra}},
                       rf_daily=stocks.rf_daily, name="sp500_etfs")
    panel.coverage = getattr(stocks, "coverage", None)
    panel.coverage_info = getattr(stocks, "coverage_info", None)
    return panel
