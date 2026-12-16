"""Event-free, vectorised-per-day portfolio backtest engine.

Conventions (the ones that decide whether a backtest is honest)
--------------------------------------------------------------
* A strategy emits **target weights** on the dates it wants to rebalance
  (a row of NaN means "no trade today"). Weights are fractions of equity;
  negative means short.
* A target decided with data up to the close of day *t* is executed at the
  close of day *t + execution_lag* and starts earning on the next day. The
  default ``execution_lag=1`` leaves a full day between seeing a price and
  trading on it: conservative, and it removes any "trade at the close you
  just used" optimism.
* Between rebalances positions **drift** with prices; turnover at the next
  rebalance is measured against the drifted book, not the old target.
* Costs: ``cost_bps`` per unit of one-way traded notional (spread + impact
  + fees). Shorts pay ``borrow_bps`` per year on their notional. Positive
  cash earns the T-bill rate; negative cash (leverage) pays T-bill plus
  ``financing_spread_bps``.
* Missing prices: a gap inside a series is booked when the price returns
  (``PricePanel.returns`` measures from the last valid close). When a
  series *ends* more than ``delisting_grace`` sessions before the data
  does, a held position takes ``delisting_return`` on the next session
  (default -30%, Shumway 1997's average for performance delistings; this
  is conservative for takeovers) and its value moves to cash. Ended
  assets cannot be bought.
* Retail realism: ``cash_yield_share`` scales the interest earned on idle
  cash (1.0 = full T-bill); ``short_rebate=False`` stops short-sale
  proceeds from earning interest, as at most retail brokers.
* ``session="co"`` strategies hold positions only overnight (close to next
  open) and round-trip every day; turnover is then ``2 * sum|w|`` per day.

Layer rule: ``strategy/`` imports only ``evaluation/`` and ``experiments/``;
the engine itself takes plain DataFrames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EngineConfig:
    cost_bps: float = 5.0
    borrow_bps: float = 50.0
    financing_spread_bps: float = 100.0
    execution_lag: int = 1
    periods_per_year: int = 252
    delisting_return: float = -0.30
    delisting_grace: int = 5
    cash_yield_share: float = 1.0
    short_rebate: bool = True


@dataclass
class BacktestOutput:
    returns: pd.Series          # net total return per day (includes cash yield)
    gross_returns: pd.Series    # before trading costs and borrow fees
    turnover: pd.Series         # one-way traded notional / equity, per day
    costs: pd.Series            # trading cost + borrow fee, per day
    gross_exposure: pd.Series   # sum |w| held
    net_exposure: pd.Series     # sum w held
    n_positions: pd.Series
    final_weights: pd.Series    # drifted book at the last date
    last_target: pd.Series      # most recent target weights (pre-lag)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "net": self.returns, "gross": self.gross_returns, "turnover": self.turnover,
            "costs": self.costs, "gross_exposure": self.gross_exposure,
            "net_exposure": self.net_exposure, "n_positions": self.n_positions,
        })


def run_backtest(targets: pd.DataFrame, returns: pd.DataFrame, rf_daily: pd.Series | None = None,
                 config: EngineConfig | None = None, session: str = "cc",
                 risk=None, prices: pd.DataFrame | None = None) -> BacktestOutput:
    """Simulate a book that trades to ``targets`` and earns ``returns``.

    ``targets`` and ``returns`` must share index and columns. ``returns`` is
    the per-day return of each asset over the session being held (close to
    close for ``session="cc"``, previous close to open for ``"co"``).

    ``risk`` is an optional risk overlay (``trading.core.risk.RiskManager``
    or anything with ``on_close``, ``filter_target`` and ``on_fill``); it
    needs closing ``prices``. Exits it demands are executed with the same
    execution lag as strategy trades. Supported for ``session="cc"`` only.
    """
    cfg = config or EngineConfig()
    targets = targets.reindex(index=returns.index, columns=returns.columns)
    idx = returns.index
    rf = (rf_daily.reindex(idx).ffill().fillna(0.0).to_numpy()
          if rf_daily is not None else np.zeros(len(idx)))
    R = returns.to_numpy(dtype=float)
    ok = np.isfinite(R)
    n_rows = len(idx)
    # first bar after a series' last valid return, if it ended early ("dead")
    last_ok = np.where(ok.any(axis=0), n_rows - 1 - np.argmax(ok[::-1], axis=0), -1)
    dead_from = np.where((last_ok >= 0) & (last_ok < n_rows - 1 - cfg.delisting_grace),
                         last_ok + 1, n_rows + 1)
    R = np.where(ok, R, 0.0)
    for j in np.flatnonzero(dead_from < n_rows):
        R[dead_from[j], j] = cfg.delisting_return
    alive = np.arange(n_rows)[:, None] < dead_from[None, :]          # tradable on bar t

    # Execution lag: a target formed at t trades at the close of t + lag.
    # For "cc" that trade sits in row t + lag (the trade happens at that
    # row's close). For "co" row d holds the session close d-1 -> open d, so
    # a position bought at the close of t + lag lives in row t + lag + 1.
    shift = cfg.execution_lag + (1 if session == "co" else 0)
    T = targets.shift(shift).to_numpy(dtype=float)
    is_trade = ~np.all(np.isnan(T), axis=1)
    T = np.nan_to_num(T, nan=0.0)

    n, m = R.shape
    cost_rate = cfg.cost_bps / 1e4
    borrow_daily = cfg.borrow_bps / 1e4 / cfg.periods_per_year
    fin_spread = cfg.financing_spread_bps / 1e4 / cfg.periods_per_year

    gross = np.zeros(n)
    net = np.zeros(n)
    turn = np.zeros(n)
    costs = np.zeros(n)
    gexp = np.zeros(n)
    nexp = np.zeros(n)
    npos = np.zeros(n)
    w = np.zeros(m)

    def cash_return(t, w):
        cash = 1.0 - w.sum()
        if cash < 0:
            return cash * (rf[t] + fin_spread)
        earning = cash if cfg.short_rebate else min(cash, max(0.0, 1.0 - float(np.maximum(w, 0).sum())))
        return earning * rf[t] * cfg.cash_yield_share

    if risk is not None:
        if session != "cc":
            raise ValueError("risk overlay is only supported for close-to-close strategies")
        if prices is None:
            raise ValueError("risk overlay needs closing prices")
        P = prices.reindex(index=idx, columns=returns.columns).to_numpy(dtype=float)
        cols = returns.columns
    pending: dict[int, dict] = {}   # bar -> {"exit": set, "liquidate": bool, "resync": bool}
    equity = 1.0

    if session == "co":
        # Positions opened at the close of d-1, closed at the open of d:
        # no drift, a full round trip every day.
        for t in range(n):
            w = np.where(alive[t], T[t], 0.0)
            asset = float(w @ R[t])
            cash_ret = cash_return(t, w)
            borrow = borrow_daily * float(np.abs(np.minimum(w, 0)).sum())
            tr = 2.0 * float(np.abs(w).sum())
            c = tr * cost_rate + borrow
            gross[t] = asset + cash_ret
            net[t] = gross[t] - c
            turn[t], costs[t] = tr, c
            gexp[t], nexp[t], npos[t] = np.abs(w).sum(), w.sum(), (np.abs(w) > 1e-12).sum()
    elif session == "cc":
        last_T = np.zeros(m)          # the strategy's most recent target
        for t in range(n):
            # 1) earn today's return on the book held from yesterday's close
            asset = float(w @ R[t])
            cash_ret = cash_return(t, w)
            borrow = borrow_daily * float(np.abs(np.minimum(w, 0)).sum())
            port = asset + cash_ret
            gexp[t], nexp[t], npos[t] = np.abs(w).sum(), w.sum(), (np.abs(w) > 1e-12).sum()
            # 2) drift weights to today's close; delisted names turn into cash
            denom = 1.0 + port
            if denom > 0:
                w = w * (1.0 + R[t]) / denom
            w = np.where(alive[t], w, 0.0)
            # 3) trade to target at today's close. The risk filter only knows
            #    closes up to yesterday: live, this order is sent before the close.
            tr = 0.0
            forced = pending.pop(t, None)
            if is_trade[t]:
                last_T = T[t].copy()
            if is_trade[t] or forced is not None:
                if is_trade[t] or (forced is not None and forced["resync"]):
                    new = last_T.copy()
                else:
                    new = w.copy()
                if forced is not None:
                    if forced["liquidate"]:
                        new[:] = 0.0
                    for name in forced["exit"]:
                        new[cols.get_loc(name)] = 0.0
                new = np.where(alive[t], new, 0.0)
                if risk is not None:
                    before = pd.Series(w, index=cols)
                    new = risk.filter_target(idx[t], pd.Series(new, index=cols), before).reindex(cols).to_numpy()
                    risk.on_fill(pd.Series(P[t], index=cols), before, pd.Series(new, index=cols))
                tr = float(np.abs(new - w).sum())
                w = new
            c = tr * cost_rate + borrow
            gross[t] = port
            net[t] = port - c
            turn[t], costs[t] = tr, c
            equity *= 1.0 + net[t]
            # 4) the risk overlay judges today's close; what it decides trades after the lag
            if risk is not None:
                act = risk.on_close(idx[t], pd.Series(P[t], index=cols), pd.Series(w, index=cols), equity)
                if act["exit"] or act["liquidate"] or act.get("resync"):
                    slot = pending.setdefault(t + cfg.execution_lag,
                                              {"exit": set(), "liquidate": False, "resync": False})
                    slot["exit"].update(act["exit"])
                    slot["liquidate"] |= act["liquidate"]
                    slot["resync"] |= bool(act.get("resync"))
    else:
        raise ValueError(f"Unknown session '{session}'")

    s = lambda a: pd.Series(a, index=idx)  # noqa: E731
    last_rows = targets.dropna(how="all")
    last_target = last_rows.iloc[-1].fillna(0.0) if len(last_rows) else pd.Series(0.0, index=returns.columns)
    return BacktestOutput(
        returns=s(net), gross_returns=s(gross), turnover=s(turn), costs=s(costs),
        gross_exposure=s(gexp), net_exposure=s(nexp), n_positions=s(npos),
        final_weights=pd.Series(w, index=returns.columns), last_target=last_target,
    )
