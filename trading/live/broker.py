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
    def submit_moc(self, orders: list[OrderIntent], tag: str) -> list[str]:
        """Submit market-on-close orders; return broker order ids."""

    @abstractmethod
    def open_orders(self) -> list[dict]: ...

    @abstractmethod
    def cancel_all(self) -> int: ...

    def place_protective_stop(self, symbol: str, qty: float, stop_price: float, tag: str) -> str | None:
        """Broker-side GTC stop (fail-safe for when this machine is down). Optional."""
        return None
