"""Broker interface and registry.

``trading.live`` imports only ``trading.core`` and broker SDKs. Adding a
broker = one ``BaseBroker`` subclass + ``@register_broker("name")``.
"""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass

from trading.core.orders import OrderIntent

_BROKERS: dict[str, type["BaseBroker"]] = {}

LIVE_CONFIRM_ENV = "TRADING_LIVE_CONFIRM"
LIVE_CONFIRM_VALUE = "I_ACCEPT_REAL_MONEY_RISK"


def register_broker(name: str):
    def deco(cls):
        _BROKERS[name] = cls
        cls.name = name
        return cls
    return deco


def get_broker_class(name: str) -> type["BaseBroker"]:
    if name not in _BROKERS:
        raise ValueError(f"Unknown broker '{name}'. Registered: {sorted(_BROKERS)}")
    return _BROKERS[name]


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    trading_blocked: bool = False


@dataclass
class SessionInfo:
    """Today's session in US/Eastern wall-clock terms (naive datetimes in ET)."""
    is_trading_day: bool
    now_et: dt.datetime
    close_et: dt.datetime | None
    previous_session: dt.date | None
    open_et: dt.datetime | None = None


class BaseBroker(ABC):
    name: str = "base"
    is_live_money: bool = False

    @abstractmethod
    def account(self) -> AccountInfo: ...

    @abstractmethod
    def positions(self) -> dict[str, float]:
        """symbol -> signed share quantity"""

    @abstractmethod
    def session(self) -> SessionInfo: ...

    @abstractmethod
    def submit(self, orders: list[OrderIntent], tag: str, tif: str = "cls") -> list[dict]:
        """Submit orders one by one (a rejection does not stop the rest):
        ``tif="cls"`` market-on-close, ``tif="opg"`` market-on-open, ``tif="day"``
        a plain market order (brokers without it raise ``ValueError``). Returns
        ``[{"symbol", "id", "error"}]``. ``tag`` starts with the account name and
        is unique per attempt; client order ids derive from it."""

    @abstractmethod
    def open_orders(self, prefix: str | None = None) -> list[dict]:
        """Open orders, optionally only those whose client order id starts with ``prefix``."""

    @abstractmethod
    def cancel_all(self, prefix: str | None = None) -> int:
        """Cancel open orders (only this account's, when ``prefix`` is given)."""

    def place_protective_stop(self, symbol: str, qty: float, stop_price: float, tag: str) -> str | None:
        """Broker-side GTC stop (fail-safe for when this machine is down). Optional."""
        return None

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        """Live last-trade prices (used to size orders). Empty if unsupported."""
        return {}

    def cancel_protective_stops(self, prefix: str) -> int:
        """Cancel this account's protective stops (client ids ``{prefix}-stop-*``)."""
        return 0

    def unfilled_today(self, account: str) -> list[dict]:
        """Today's orders of this account (client ids ``{account}-*``, protective stops
        excluded) that ended without a full fill: expired or rejected, possibly after a
        partial fill. ``[{"symbol", "status",
        "qty", "filled_qty"}]``. Orders this code cancelled itself are not included.
        Empty if unsupported (the simulator reports its rejections itself)."""
        return []
