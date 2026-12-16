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
_PANELS: dict = {}
_PROVIDED: dict = {}
_REFRESHED: dict = {}
_NEVER_CACHE = {"news_brief"}      # files that change during the day (morning and afternoon briefs)
# slow downloads of slow-moving data: refreshed at most weekly, tracked on disk across runs
_REFRESH_DAYS = {"fundamentals": 7, "ml_scores_fund": 7, "sue": 7, "net_payout": 7, "insider_buys": 1}
_STAMPS = Path("trading/state/provider_refresh.json")


def _due_refresh(req: str, today: dt.date) -> bool:
    import json
    try:
        last = json.loads(_STAMPS.read_text()).get(req)
    except Exception:
        last = None
    if last is None:
        return True
    return (today - dt.date.fromisoformat(last)).days >= _REFRESH_DAYS.get(req, 1)


def _stamp_refresh(req: str, today: dt.date) -> None:
    import json
    try:
        d = json.loads(_STAMPS.read_text())
    except Exception:
        d = {}
    d[req] = str(today)
    _STAMPS.parent.mkdir(parents=True, exist_ok=True)
    _STAMPS.write_text(json.dumps(d, indent=1, sort_keys=True))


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
        key = (universe, start, str(today))
        if key not in _PANELS:                        # one download per process, shared by accounts
            _PANELS[key] = get_universe(universe, start=start, end=str(today),
                                        refresh=refresh and not _REFRESHED.get(str(today), False))
            _REFRESHED[str(today)] = True
        panel = _PANELS[key]
        panel = panel.slice(None, pd.Timestamp(today) - pd.Timedelta(days=1))
        # Same timing as the backtest: decided at the last close, traded at the next (lag 1).
        inputs = {"execution_lag": 1}
        for req in strat.requires:
            # event data (dividends, filings) is re-downloaded once per day, then shared
            fresh = refresh and not _REFRESHED.get(f"{req}:{today}", False) and _due_refresh(req, today)
            pkey = (req, universe, str(today))
            if pkey not in _PROVIDED or req in _NEVER_CACHE:
                try:
                    _PROVIDED[pkey] = get_signal_provider(req)(panel, execution_lag=1, refresh=fresh)
                except TypeError:            # provider without a refresh option
                    _PROVIDED[pkey] = get_signal_provider(req)(panel, execution_lag=1)
                _REFRESHED[f"{req}:{today}"] = True
                if fresh:
                    _stamp_refresh(req, today)
            inputs[req] = _PROVIDED[pkey][0]
        if hasattr(strat, "live_snapshot"):       # intraday decisions (research briefs): own timestamp
            from trading.live.calendar import now_et
            now = pd.Timestamp(now_et())                # naive US/Eastern, like brief timestamps
            weights, decided_at = strat.live_snapshot(panel, inputs, now)
            last = panel.close.iloc[-1]
            bad = [t for t in weights.index[weights.abs() > 1e-9] if pd.isna(last.get(t))]
            if bad:
                raise RuntimeError(f"target includes names without a fresh close: {bad[:8]}")
            log.info("signal %s (decided %s) computed in %.0fs", strat.label(), decided_at, time.time() - t0)
            return TargetSnapshot(weights=weights.reindex(panel.close.columns, fill_value=0.0),
                                  decided_at=pd.Timestamp(decided_at), data_through=panel.close.index[-1],
                                  prices=panel.close.ffill().iloc[-1])
        sig = strat.generate(panel, inputs)
        if sig.session != "cc":
            raise ValueError(f"{cfg.strategy.name} trades session '{sig.session}'; production supports "
                             "close-to-close strategies only")
        rows = sig.targets.dropna(how="all")
        if rows.empty:
            raise RuntimeError("strategy produced no target")
        # every name that traded the session before must have a close on the latest session
        last, prev = panel.close.iloc[-1], panel.close.iloc[-2]
        stale = prev.notna() & last.isna()
        if stale.mean() > 0.02:
            raise RuntimeError(f"{int(stale.sum())} tickers have no close for {panel.close.index[-1].date()} "
                               f"(e.g. {list(stale[stale].index[:8])}); refusing to trade on stale data")
        wanted = rows.iloc[-1].fillna(0.0)
        bad = [t for t in wanted.index[wanted.abs() > 1e-9] if pd.isna(last.get(t))]
        if bad:
            raise RuntimeError(f"target includes names without a fresh close: {bad[:8]}")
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


def make_opens_fn(symbols_fn, today: dt.date):
    """Today's official opening prices (for simulated market-on-open fills)."""
    def opens_fn() -> pd.Series:
        import yfinance as yf
        syms = sorted(set(symbols_fn()) | {"SPY"})
        raw = yf.download(syms, start=str(today), end=str(today + dt.timedelta(days=1)),
                          auto_adjust=False, progress=False)["Open"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(syms[0])
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None)
        if raw.empty or raw.index[-1].date() != today:
            raise RuntimeError(f"no opening prices for {today} yet")
        return raw.iloc[-1].dropna()
    return opens_fn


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
