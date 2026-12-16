"""Registry of signal providers: functions that turn a price panel (plus any
outside data they load themselves) into inputs a strategy ``requires``.

Signature: ``provider(panel, execution_lag=1, **kwargs) -> (data, diagnostics)``.
``data`` is passed to the strategy as ``inputs[name]``; ``diagnostics`` is a
dict of floats / Series stored with the results.

Providers live in ``experiments/cross_sectional.py`` and any module named
``experiments/provider_*.py``; they are discovered automatically, so adding
one never requires editing this file.
"""
from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Callable

_PROVIDERS: dict[str, Callable] = {}
_LOADED = False


def register_signal_provider(name: str):
    def decorator(fn):
        _PROVIDERS[name] = fn
        return fn
    return decorator


def _load_all() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    importlib.import_module("experiments.cross_sectional")
    pkg_dir = Path(__file__).parent
    for mod in pkgutil.iter_modules([str(pkg_dir)]):
        if mod.name.startswith("provider_"):
            importlib.import_module(f"experiments.{mod.name}")


def get_signal_provider(name: str) -> Callable:
    _load_all()
    if name not in _PROVIDERS:
        raise ValueError(f"Unknown signal provider '{name}'. Registered: {sorted(_PROVIDERS)}")
    return _PROVIDERS[name]


def list_signal_providers() -> list[str]:
    _load_all()
    return sorted(_PROVIDERS)
