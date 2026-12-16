"""Backtest a strategy with and without the production risk overlay.

The overlay is the same ``RiskManager`` the live trader uses, driven by the
same engine as all research backtests, so "what the stop loss would have
done" is measured, not assumed.

Layer rule: imports ``strategy``, ``evaluation`` and ``trading.core`` only;
the caller passes the panel and the strategy's provider inputs.
"""
from __future__ import annotations

import pandas as pd

from evaluation.performance import cagr, max_drawdown, sharpe
from strategy.engine import EngineConfig, run_backtest
from trading.core.risk import RiskLimits, RiskManager


def _stats(r: pd.Series, out) -> dict:
    return {"sharpe": sharpe(r), "cagr": cagr(r), "max_dd": max_drawdown(r),
            "vol": float(r.std() * 252 ** 0.5), "turnover": float(out.turnover.sum() / (len(r) / 252)),
            "avg_gross": float(out.gross_exposure.mean())}


def compare_overlays(signal, panel, overlays: dict[str, RiskLimits], engine: EngineConfig,
                     start=None, end=None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run ``signal`` (a StrategySignal) through each overlay.

    Returns (one row of stats per overlay, risk events per overlay). The
    ``"none"`` row is always included. Stats are over [start, end] from the
    first day the plain strategy holds anything.
    """
    rets = panel.returns(signal.session)
    rows, events = {}, {}
    base = run_backtest(signal.targets, rets, panel.rf_daily, engine, session=signal.session)
    live = base.gross_exposure[base.gross_exposure > 1e-9]
    s = max(pd.Timestamp(start), live.index[0]) if start is not None and len(live) else (
        live.index[0] if len(live) else None)
    rows["none"] = _stats(base.returns.loc[s:end], base)
    for name, limits in overlays.items():
        rm = RiskManager(limits)
        out = run_backtest(signal.targets, rets, panel.rf_daily, engine, session=signal.session,
                           risk=rm, prices=panel.close)
        rows[name] = _stats(out.returns.loc[s:end], out)
        ev = rm.events_frame()
        events[name] = ev
        rows[name]["n_stops"] = int(ev["kind"].isin(["stop_loss", "trailing_stop"]).sum()) if len(ev) else 0
        rows[name]["n_breakers"] = int((ev["kind"] == "circuit_breaker").sum()) if len(ev) else 0
    return pd.DataFrame(rows).T, events
