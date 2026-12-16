"""Risk limits and stop losses, shared by the backtester and the live trader.

One implementation, two callers: ``strategy.engine.run_backtest`` drives it
bar by bar in simulation, and ``trading.live.trader`` drives it once a day
in production. A rule that has not been backtested is never traded.

Timing contract (identical in backtest and live)
------------------------------------------------
* ``on_close`` runs on closing prices of session *t*. Stops and the
  circuit breaker are judged on closes only (daily data cannot see
  intraday paths), and any exit they demand is executed with the same
  execution lag as strategy trades, i.e. at the close of *t + lag*.
  Live, that is a market-on-close order on the next session.
* ``filter_target`` is applied to every target before it is traded:
  cooldowns, circuit breaker, daily-loss halt, position and exposure caps.
  It only ever uses state set by *earlier* closes: a trade at the close of
  *t* is submitted before that close is known (live, a market-on-close
  order goes in around 15:50), so the backtest calls ``filter_target``
  before ``on_close`` on the same bar.
* When the circuit breaker resets or a stop cooldown expires, ``on_close``
  returns ``resync=True`` so the caller trades back to the strategy's
  latest target (strategies that emit targets rarely would otherwise sit
  in cash forever).
* ``on_close`` is idempotent per date (a second call for the same session
  is ignored), takes ``flow`` (deposits minus withdrawals) so cash flows
  are not mistaken for gains or losses, and ``adjust_for_split`` rescales
  stored entry prices when live prices are not split-adjusted.
* ``on_fill`` records entry prices after a trade, for the stops.

Live trading additionally places wide broker-side stop orders
(``catastrophic_stop``) as a fail-safe for when the scheduler is down;
those are not part of this model because they should never trigger in
normal operation.

This module imports nothing from the project.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class RiskLimits:
    #: exit a long when close <= entry * (1 - stop_loss); mirrored for shorts. None = off
    stop_loss: float | None = 0.15
    #: exit when close <= highest close since entry * (1 - trailing_stop). None = off
    trailing_stop: float | None = None
    #: sessions a stopped-out name may not be re-entered
    stop_cooldown: int = 21
    #: largest |weight| of any single name
    max_position_weight: float = 0.10
    #: largest sum of |weights|
    max_gross_exposure: float = 1.0
    #: largest |sum of weights|
    max_net_exposure: float = 1.0
    #: liquidate everything when equity falls this far below its peak. None = off
    portfolio_drawdown_limit: float | None = 0.25
    #: sessions to stay in cash after the circuit breaker trips
    breaker_cooldown: int = 21
    #: after a one-day loss this large, block any increase in exposure next session. None = off
    daily_loss_limit: float | None = 0.05
    #: names never limited by max_position_weight (index hedges / ETFs used as cash proxies)
    exempt_from_position_cap: tuple[str, ...] = ("SPY",)
    #: live only: broker-side GTC stop at entry * (1 - catastrophic_stop), a fail-safe
    catastrophic_stop: float | None = 0.30

    @classmethod
    def from_dict(cls, d: dict | None) -> "RiskLimits":
        d = dict(d or {})
        if "exempt_from_position_cap" in d:
            d["exempt_from_position_cap"] = tuple(d["exempt_from_position_cap"])
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown risk limits: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def disabled(cls) -> "RiskLimits":
        """No stops, no breaker; caps wide open. Used to compare against."""
        return cls(stop_loss=None, trailing_stop=None, max_position_weight=10.0,
                   max_gross_exposure=10.0, max_net_exposure=10.0,
                   portfolio_drawdown_limit=None, daily_loss_limit=None, catastrophic_stop=None)


@dataclass
class RiskEvent:
    bar: int
    date: str
    kind: str          # stop_loss | trailing_stop | circuit_breaker | breaker_reset | daily_loss_halt | cap
    asset: str | None
    detail: str


@dataclass
class _Position:
    side: float        # +1 long, -1 short
    entry: float
    extreme: float     # best close since entry (peak for longs, trough for shorts)


@dataclass
class RiskState:
    bar: int = -1
    last_date: str | None = None
    equity_peak: float | None = None
    last_equity: float | None = None
    breaker_until: int = -1
    halt_increases_on: int = -1
    cooldown_until: dict[str, int] = field(default_factory=dict)
    positions: dict[str, dict] = field(default_factory=dict)


class RiskManager:
    """Stateful risk overlay. Create one per backtest or live account."""

    def __init__(self, limits: RiskLimits | None = None, state: RiskState | None = None):
        self.limits = limits or RiskLimits()
        self.state = state or RiskState()
        self.events: list[RiskEvent] = []

    # ── persistence (live) ────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return {"limits": asdict(self.limits), "state": asdict(self.state)}

    @classmethod
    def from_dict(cls, d: dict) -> "RiskManager":
        return cls(RiskLimits.from_dict(d.get("limits")), RiskState(**d.get("state", {})))

    # ── helpers ───────────────────────────────────────────────────────────
    def _log(self, date, kind, asset, detail):
        self.events.append(RiskEvent(self.state.bar, str(pd.Timestamp(date).date()), kind, asset, detail))

    @property
    def breaker_active(self) -> bool:
        return self.state.breaker_until >= 0 and self.state.bar <= self.state.breaker_until

    # ── daily check on closing prices ─────────────────────────────────────
    def register_external_exit(self, date, name: str, reason: str) -> None:
        """A position closed outside the strategy (e.g. the broker-side catastrophic
        stop fired): treat it as a stop, with the usual re-entry cooldown."""
        self.state.positions.pop(name, None)
        self.state.cooldown_until[name] = self.state.bar + self.limits.stop_cooldown
        self._log(date, "external_exit", name, reason)

    def adjust_for_split(self, name: str, ratio: float) -> None:
        """A ``ratio``-for-1 split: divide stored entry/extreme prices by it."""
        pos = self.state.positions.get(name)
        if pos is not None and ratio > 0:
            pos["entry"] /= ratio
            pos["extreme"] /= ratio

    def on_close(self, date, prices: pd.Series, weights: pd.Series, equity: float,
                 flow: float = 0.0) -> dict:
        """Judge stops and portfolio limits on today's closes.

        Returns an action dict: ``{"exit": [names], "liquidate": bool,
        "resync": bool}``. The caller executes it with its usual execution lag.
        ``flow`` is net external cash added to the account since the last
        call (already included in ``equity``).
        """
        L, S = self.limits, self.state
        action = {"exit": [], "liquidate": False, "resync": False}
        day = str(pd.Timestamp(date).date())
        if S.last_date == day:
            return action                      # already processed this session
        S.last_date = day
        S.bar += 1
        if flow:
            if S.equity_peak is not None:
                S.equity_peak += flow
            if S.last_equity is not None:
                S.last_equity += flow

        for name, until in list(S.cooldown_until.items()):
            if S.bar > until:
                del S.cooldown_until[name]
                action["resync"] = True

        # Circuit breaker: reset after cooldown, with a fresh equity peak.
        if S.breaker_until >= 0 and S.bar == S.breaker_until + 1:
            S.equity_peak = equity
            action["resync"] = True
            self._log(date, "breaker_reset", None, f"resuming at equity {equity:.4f}")
        if S.equity_peak is None or equity > S.equity_peak:
            S.equity_peak = equity
        if (L.portfolio_drawdown_limit is not None and not self.breaker_active
                and equity <= S.equity_peak * (1 - L.portfolio_drawdown_limit)):
            S.breaker_until = S.bar + L.breaker_cooldown
            action["liquidate"] = True
            self._log(date, "circuit_breaker", None,
                      f"equity {equity:.4f} is {equity / S.equity_peak - 1:.1%} from peak; cash for "
                      f"{L.breaker_cooldown} sessions")

        if L.daily_loss_limit is not None and S.last_equity:
            day = equity / S.last_equity - 1
            if day <= -L.daily_loss_limit:
                S.halt_increases_on = S.bar      # blocks the trade submitted next session
                self._log(date, "daily_loss_halt", None, f"day return {day:.1%}; no increases next session")
        S.last_equity = equity

        # Per-position stops on closes.
        for name, pos in list(S.positions.items()):
            px = prices.get(name, np.nan)
            w = float(weights.get(name, 0.0))
            if not np.isfinite(px) or abs(w) < 1e-12:
                if abs(w) < 1e-12:
                    S.positions.pop(name, None)
                continue
            if pos.get("exiting"):
                continue          # exit already scheduled; don't fire twice during the lag
            side = pos["side"]
            pos["extreme"] = max(pos["extreme"], px) if side > 0 else min(pos["extreme"], px)
            hit = None
            if L.stop_loss is not None:
                if side > 0 and px <= pos["entry"] * (1 - L.stop_loss):
                    hit = "stop_loss"
                if side < 0 and px >= pos["entry"] * (1 + L.stop_loss):
                    hit = "stop_loss"
            if hit is None and L.trailing_stop is not None:
                if side > 0 and px <= pos["extreme"] * (1 - L.trailing_stop):
                    hit = "trailing_stop"
                if side < 0 and px >= pos["extreme"] * (1 + L.trailing_stop):
                    hit = "trailing_stop"
            if hit:
                action["exit"].append(name)
                pos["exiting"] = True
                S.cooldown_until[name] = S.bar + L.stop_cooldown
                self._log(date, hit, name, f"close {px:.4f} vs entry {pos['entry']:.4f}")
        return action

    # ── every target passes through here before trading ───────────────────
    def filter_target(self, date, target: pd.Series, current: pd.Series) -> pd.Series:
        L, S = self.limits, self.state
        t = target.reindex(current.index.union(target.index)).fillna(0.0).astype(float)
        cur = current.reindex(t.index).fillna(0.0)

        if self.breaker_active:
            return t * 0.0
        for name, until in S.cooldown_until.items():
            if S.bar <= until and name in t.index and abs(t[name]) > abs(cur[name]):
                t[name] = cur[name]          # may reduce or hold, never re-enter / add
        if S.halt_increases_on >= 0 and S.bar == S.halt_increases_on:
            grow = t.abs() > cur.abs()
            t[grow] = cur[grow]

        capped = [n for n in t.index if n not in L.exempt_from_position_cap]
        over = t[capped].abs() > L.max_position_weight + 1e-12
        if over.any():
            names = list(t[capped][over].index)
            t[names] = np.sign(t[names]) * L.max_position_weight
        gross = float(t.abs().sum())
        if gross > L.max_gross_exposure + 1e-12:
            t *= L.max_gross_exposure / gross
        net = float(t.sum())
        if abs(net) > L.max_net_exposure + 1e-12:
            t *= L.max_net_exposure / abs(net)
        return t

    # ── after a trade ─────────────────────────────────────────────────────
    def on_fill(self, prices: pd.Series, before: pd.Series, after: pd.Series) -> None:
        """Track entry prices (average cost on adds; reset on new or flipped positions)."""
        S = self.state
        names = set(before.index[before.abs() > 1e-12]) | set(after.index[after.abs() > 1e-12])
        for name in names:
            b, a = float(before.get(name, 0.0)), float(after.get(name, 0.0))
            px = float(prices.get(name, np.nan))
            if abs(a) < 1e-12:
                S.positions.pop(name, None)
                continue
            if not np.isfinite(px):
                continue
            side = float(np.sign(a))
            pos = S.positions.get(name)
            if pos is None or abs(b) < 1e-12 or np.sign(b) != side:
                S.positions[name] = {"side": side, "entry": px, "extreme": px}
            elif abs(a) > abs(b):
                add = abs(a) - abs(b)
                pos["entry"] = (pos["entry"] * abs(b) + px * add) / abs(a)

    def events_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(e) for e in self.events])
