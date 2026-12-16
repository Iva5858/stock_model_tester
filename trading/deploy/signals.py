"""Wire a registered research strategy into the live trader.

The live target is produced by exactly the code path the backtests use:
universe -> signal providers -> ``strategy.generate`` -> latest target row.
Data are cut at the previous session so a partial intraday bar can never
leak in (Yahoo returns today's unfinished bar during market hours).
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd

from data import get_universe
from experiments.providers import get_signal_provider
from strategy.library import get_strategy
from trading.core.config import TradingConfig
from trading.live.trader import TargetSnapshot

log = logging.getLogger("trading")


def make_target_fn(cfg: TradingConfig, today: dt.date, refresh: bool = True, start: str = "2000-01-01"):
    def target_fn() -> TargetSnapshot:
        cls = get_strategy(cfg.strategy.name)
        strat = cls(**cfg.strategy.params)
        universe = cfg.strategy.universe or cls.default_universe
        intervals = Path("data/universes/sp500_history_intervals.csv")
        if universe == "sp500_pit" and intervals.exists():
            age = (time.time() - intervals.stat().st_mtime) / 86400
            if age > 90:
                log.warning("S&P 500 membership file is %.0f days old: index additions since then are "
                            "missing. Refresh data/universes/sp500_history_intervals.csv.", age)
        t0 = time.time()
        panel = get_universe(universe, start=start, end=str(today), refresh=refresh)
        panel = panel.slice(None, pd.Timestamp(today) - pd.Timedelta(days=1))
        inputs = {"execution_lag": 0}
        for req in cls.requires:
            scores, _ = get_signal_provider(req)(panel, execution_lag=1)
            inputs[req] = scores
        sig = strat.generate(panel, inputs)
        if sig.session != "cc":
            raise ValueError(f"{cfg.strategy.name} trades session '{sig.session}'; production supports "
                             "close-to-close strategies only")
        rows = sig.targets.dropna(how="all")
        if rows.empty:
            raise RuntimeError("strategy produced no target")
        log.info("signal %s computed in %.0fs", strat.label(), time.time() - t0)
        return TargetSnapshot(weights=rows.iloc[-1].fillna(0.0), decided_at=rows.index[-1],
                              data_through=panel.close.index[-1], prices=panel.close.ffill().iloc[-1])
    return target_fn


def make_closes_fn(symbols_fn, today: dt.date):
    """Today's official closes for the symbols we hold (after the close)."""
    def closes_fn() -> pd.Series:
        import yfinance as yf
        syms = sorted(set(symbols_fn()) | {"SPY"})      # SPY: never an empty request
        raw = yf.download(syms, start=str(today), end=str(today + dt.timedelta(days=1)),
                          auto_adjust=False, progress=False)["Close"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(syms[0])
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None)
        if raw.empty or raw.index[-1].date() != today:
            raise RuntimeError(f"no closing prices for {today} yet")
        return raw.iloc[-1].dropna()
    return closes_fn


def splits_today(symbols, today: dt.date) -> dict[str, float]:
    """symbol -> split ratio for splits effective today (live prices are not split-adjusted)."""
    import yfinance as yf
    out = {}
    for s in symbols:
        try:
            sp = yf.Ticker(s).splits
        except Exception:                      # network hiccup: never block the run on this
            continue
        if len(sp):
            sp.index = pd.DatetimeIndex(sp.index).tz_localize(None)
            hit = sp[sp.index.date == today]
            if len(hit):
                out[s] = float(hit.iloc[-1])
    return out
