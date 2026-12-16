from .base_loader import BaseLoader, _LOADER_REGISTRY, register_loader, get_loader_class
from .csv_loader import CSVLoader  # noqa: F401 — triggers @register_loader("csv")
from .yfinance_loader import YFinanceLoader  # noqa: F401 — triggers @register_loader("yfinance")
from .fred_loader import FREDLoader  # noqa: F401 — triggers @register_loader("fred")
from .kalshi import KalshiLoader  # noqa: F401 — triggers @register_loader("kalshi")


def get_loader(name: str) -> BaseLoader:
    """Return an instantiated loader by name (backward-compatible entry point)."""
    cls = get_loader_class(name)
    return cls()
from .panel import PricePanel, load_ohlcv, load_risk_free, load_ff_factors  # noqa: F401
from .universe import get_universe, list_universes, register_universe  # noqa: F401
