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
``sector_etfs`` and ``spy`` have no survivorship bias: every fund listed
has traded continuously since 1998 / 1993.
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
