"""Registered trading strategies. Importing this package registers them all:
every module in this folder is imported, so a new strategy file needs no
edit here."""
import importlib
import pkgutil
from pathlib import Path

from .base import (BaseStrategy, StrategySignal, get_strategy, list_strategies,  # noqa: F401
                   register_strategy)

for _mod in pkgutil.iter_modules([str(Path(__file__).parent)]):
    if _mod.name != "base" and not _mod.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_mod.name}")
