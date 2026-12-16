"""Investing machinery: broker adapters and the daily trading loop."""
from . import sim_broker  # noqa: F401  (registers "sim")
from . import alpaca_broker  # noqa: F401  (registers "alpaca"; SDK imported lazily)
from .broker import BaseBroker, get_broker_class, register_broker  # noqa: F401
