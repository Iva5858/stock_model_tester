"""Turn target weights into broker orders. Pure functions, no I/O.

The planner never makes the book bigger than asked: share quantities are
rounded *toward* the current position, so rounding can only leave a little
extra cash. Sells are listed before buys.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd

from .config import OrderConfig


class OrderCheckError(RuntimeError):
    """A pre-trade check failed: nothing may be submitted."""


@dataclass
class OrderIntent:
    symbol: str
    side: str            # "buy" | "sell"
    qty: float
    est_price: float
    reason: str = "rebalance"

    @property
    def notional(self) -> float:
        return self.qty * self.est_price

    def to_dict(self) -> dict:
        return {**asdict(self), "notional": round(self.notional, 2)}


def current_weights(positions: dict[str, float], prices: pd.Series, capital: float) -> pd.Series:
    """Position market values as fractions of the strategy's capital."""
    if capital <= 0:
        raise OrderCheckError("capital must be positive")
    w = {s: q * float(prices[s]) / capital for s, q in positions.items() if s in prices and q}
    return pd.Series(w, dtype=float)


def plan_orders(target: pd.Series, positions: dict[str, float], prices: pd.Series,
                capital: float, cfg: OrderConfig) -> list[OrderIntent]:
    """Orders that move ``positions`` (shares) to ``target`` (weights of ``capital``)."""
    target = target.fillna(0.0)
    if not cfg.allow_short and (target < -1e-12).any():
        raise OrderCheckError(f"short targets not allowed: {list(target[target < 0].index)[:5]}")
    names = sorted(set(target.index[target.abs() > 1e-12]) | {s for s, q in positions.items() if q})
    missing = [s for s in names if not (s in prices and math.isfinite(float(prices[s])) and prices[s] > 0)]
    if missing:
        raise OrderCheckError(f"no valid price for {missing[:10]}")

    orders = []
    for s in names:
        px = float(prices[s])
        have = float(positions.get(s, 0.0))
        want_w = float(target.get(s, 0.0))
        if abs(want_w - have * px / capital) < cfg.min_weight_change and want_w != 0.0:
            continue
        want = want_w * capital / px
        if cfg.whole_shares:
            # round toward the current position: never trade more than asked
            want = math.floor(want) if want >= have else math.ceil(want)
            if want_w == 0.0:
                want = 0.0
        delta = want - have
        if abs(delta) < 1e-9:
            continue
        intent = OrderIntent(s, "buy" if delta > 0 else "sell", abs(delta), px,
                             "exit" if want == 0 else "rebalance")
        if intent.notional < cfg.min_order_notional and want != 0:
            continue
        orders.append(intent)
    return sorted(orders, key=lambda o: (o.side != "sell", o.symbol))


def check_orders(orders: list[OrderIntent], capital: float, cfg: OrderConfig) -> None:
    """Fat-finger and turnover guards. Raises OrderCheckError."""
    big = [o for o in orders if o.notional > cfg.max_order_notional]
    if big:
        raise OrderCheckError("order above max_order_notional: "
                              + ", ".join(f"{o.side} {o.qty:g} {o.symbol} ≈ ${o.notional:,.0f}" for o in big[:5]))
    traded = sum(o.notional for o in orders)
    if traded > cfg.max_turnover * capital:
        raise OrderCheckError(f"turnover ${traded:,.0f} exceeds {cfg.max_turnover:.0%} of capital ${capital:,.0f}")
