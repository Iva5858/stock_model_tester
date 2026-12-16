"""Strategy registry and the shared helpers strategies are built from.

A strategy is a class with ``@register_strategy("name")`` that turns a price
panel into target weights. Adding one is one class + one decorator.

The panel is passed in by the CLI (``data.PricePanel``); this module only
relies on its attributes (duck typing), so ``strategy/`` never imports
``data/``, as the dependency DAG requires.

No-look-ahead contract: the target row for date *t* may only use data up
to and including the close of *t*. ``tests/test_strategies.py`` enforces
this for every registered strategy by truncating the panel and checking
that past targets do not change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

_STRATEGY_REGISTRY: dict[str, type["BaseStrategy"]] = {}

HEDGE = "SPY"   # the index ETF strategies hedge with or park spare weight in


def register_strategy(name: str):
    def decorator(cls):
        cls.name = name
        _STRATEGY_REGISTRY[name] = cls
        return cls
    return decorator


def get_strategy(name: str) -> type["BaseStrategy"]:
    if name not in _STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Registered: {sorted(_STRATEGY_REGISTRY)}")
    return _STRATEGY_REGISTRY[name]


def list_strategies() -> dict[str, type["BaseStrategy"]]:
    return dict(sorted(_STRATEGY_REGISTRY.items()))


class PanelLike(Protocol):
    close: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    membership: pd.DataFrame
    sectors: dict
    rf_daily: pd.Series | None

    def returns(self, kind: str = "cc") -> pd.DataFrame: ...


@dataclass
class StrategySignal:
    """What a strategy hands to the engine."""
    targets: pd.DataFrame          # date x ticker; NaN row = no trade
    session: str = "cc"            # "cc" close-to-close, "co" overnight only
    diagnostics: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    name: str = "base"
    #: universe the strategy was designed for (CLI default)
    default_universe: str = "sp500_pit"
    #: one-line description and the paper it comes from
    description: str = ""
    reference: str = ""
    #: extra inputs computed by an ``experiments/`` signal provider
    requires: tuple[str, ...] = ()
    #: parameters with their defaults; constructor kwargs override
    defaults: dict[str, Any] = {}
    #: parameter grid explored by ``alpha sensitivity`` (dev period only)
    grid: dict[str, list] = {}
    #: failed its out-of-sample test badly; kept for reproducibility, hidden from ``alpha list``
    archived: bool = False

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; "
                             f"accepted: {sorted(self.defaults)}")
        self.params = {**self.defaults, **params}

    @abstractmethod
    def generate(self, panel: PanelLike, inputs: dict | None = None) -> StrategySignal: ...

    @classmethod
    def example_inputs(cls, panel: PanelLike) -> dict:
        """Synthetic stand-ins for ``requires`` inputs, used by the offline
        look-ahead test. They must be built from data up to each date only
        (so truncating the panel cannot change past values)."""
        return {}

    def label(self) -> str:
        changed = {k: v for k, v in self.params.items() if self.defaults.get(k) != v}
        if not changed:
            return self.name
        return self.name + "[" + ",".join(f"{k}={v}" for k, v in sorted(changed.items())) + "]"


# ── Calendar helpers ─────────────────────────────────────────────────────────

def rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """True on the last available trading day of each period.

    Decided from the date alone (a period ends when the next row starts a
    new period) would peek one row ahead, so instead the *first* trading day
    of each new period is flagged and the strategy uses data up to that
    day's close. ``freq``: "D", "W", "M", "Q".
    """
    s = pd.Series(index, index=index)
    if freq == "D":
        return pd.Series(True, index=index)
    key = {"W": s.dt.isocalendar().week.astype(int) + 100 * s.dt.isocalendar().year.astype(int),
           "M": s.dt.month + 100 * s.dt.year,
           "Q": s.dt.quarter + 10 * s.dt.year}[freq]
    flag = key != key.shift(1)
    flag.iloc[0] = False
    return flag


def sparse_targets(weights: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Keep target rows only on rebalance dates (NaN elsewhere = hold)."""
    out = weights.copy()
    out.loc[~mask.reindex(out.index, fill_value=False)] = np.nan
    return out


# ── Cross-sectional helpers ──────────────────────────────────────────────────

def eligible(panel: PanelLike, min_history: int = 252, min_dollar_volume: float = 0.0) -> pd.DataFrame:
    """Members with enough price history (and liquidity) to be traded."""
    hist = panel.close.notna().rolling(min_history, min_periods=min_history).sum() >= min_history * 0.95
    ok = panel.membership & hist & panel.close.notna()
    if min_dollar_volume > 0:
        dv = (panel.close * panel.volume).rolling(21, min_periods=10).median()
        ok &= dv >= min_dollar_volume
    return ok


def demean_by_group(scores: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Subtract the per-date group (sector) mean: a sector-neutral score."""
    labels = pd.Series({c: groups.get(c, "NA") for c in scores.columns})
    out = scores.copy()
    for g, cols in labels.groupby(labels).groups.items():
        cols = list(cols)
        out[cols] = scores[cols].sub(scores[cols].mean(axis=1), axis=0)
    return out


def quantile_weights(scores: pd.DataFrame, valid: pd.DataFrame, quantile: float = 0.1,
                     long_short: bool = False, scale: pd.DataFrame | None = None,
                     min_names: int = 5) -> pd.DataFrame:
    """Equal (or ``scale``-weighted) top-quantile long book, optionally
    minus a bottom-quantile short book.

    Long-only books sum to 1. Long-short books are dollar neutral with 0.5
    long and 0.5 short, i.e. 1.0 gross. ``scale`` (e.g. inverse volatility)
    tilts weights within each leg.
    """
    s = scores.where(valid)
    n_valid = s.notna().sum(axis=1)
    pct = s.rank(axis=1, pct=True)
    long_mask = pct > 1.0 - quantile
    short_mask = pct <= quantile
    base = scale.where(valid) if scale is not None else pd.DataFrame(1.0, index=s.index, columns=s.columns)

    def leg(mask: pd.DataFrame, total: float) -> pd.DataFrame:
        w = base.where(mask, 0.0).fillna(0.0)
        tot = w.sum(axis=1)
        return w.div(tot.where(tot > 0), axis=0).fillna(0.0) * total

    if long_short:
        w = leg(long_mask, 0.5) - leg(short_mask, 0.5)
    else:
        w = leg(long_mask, 1.0)
    w[n_valid < min_names / max(quantile, 1e-9)] = 0.0
    return w


def rolling_beta(asset_returns: pd.DataFrame, market: pd.Series, window: int = 252) -> pd.DataFrame:
    """Rolling OLS beta of every column on ``market`` (only past data)."""
    mp = max(window // 2, 20)
    m_var = market.rolling(window, min_periods=mp).var()
    cov = asset_returns.rolling(window, min_periods=mp).cov(market)
    return cov.div(m_var, axis=0)


def inverse_vol(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    vol = returns.rolling(window, min_periods=window // 2).std()
    return 1.0 / vol.where(vol > 0)


def without(ok: pd.DataFrame, ticker: str = HEDGE) -> pd.DataFrame:
    """A copy of an eligibility mask with ``ticker`` (default SPY) excluded."""
    if ticker in ok.columns:
        ok = ok.copy()
        ok[ticker] = False
    return ok


def hold_monthly(df: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hold a frame's value fixed within each month (changes only at month starts)."""
    return df.where(rebalance_mask(index, "M"), axis=0).ffill()


# ── Research-brief helpers (strategies that require "news_brief") ───────────

def empty_briefs() -> pd.DataFrame:
    return pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([]))


def brief_frame(inputs: dict | None) -> pd.DataFrame:
    """The ``news_brief`` input sorted by time, or an empty frame."""
    f = (inputs or {}).get("news_brief")
    if f is None or len(f) == 0:
        return empty_briefs()
    return f.sort_index()


def brief_row(index: pd.DatetimeIndex, t: pd.Timestamp) -> pd.Timestamp | None:
    """Target row for a brief written at ``t``: the last session strictly before
    t's date (with the engine's one-session lag it trades at the close of t's
    day). None when t is before the panel starts."""
    pos = index.searchsorted(pd.Timestamp(t.date()), side="left") - 1
    return index[pos] if pos >= 0 else None


def write_row(targets: pd.DataFrame, row: pd.Timestamp, w: pd.Series) -> None:
    """Set a whole target row: ``w`` where given, 0 elsewhere."""
    targets.loc[row] = 0.0
    if len(w):
        targets.loc[row, w.index] = w.values
