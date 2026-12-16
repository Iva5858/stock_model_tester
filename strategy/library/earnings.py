"""Post-earnings-announcement drift on the earnings-announcement return.

Pre-registration v4, rows 2a / 2b. The input ``earnings_ear`` (from
``experiments/provider_earnings.py``) holds each event's EAR on the date it
becomes known (close of d0+1). On that date the event enters the book when
its EAR is above the 80th percentile (long) or, for the long-short version,
below the 20th percentile (short) of all EARs that became known in the
trailing 252 sessions, this date's included. A position is held for 60
sessions from its entry date; the book is equal weight across held names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, register_strategy

LOOKBACK = 252
HOLD = 60
UPPER = 0.8
LOWER = 0.2


def trailing_thresholds(ear: pd.DataFrame, lookback: int = LOOKBACK,
                        upper: float = UPPER, lower: float = LOWER) -> pd.DataFrame:
    """Per date, the ``lower``/``upper`` quantiles of every EAR known in the
    trailing ``lookback`` sessions (inclusive). Computed only on dates with
    a new EAR; NaN elsewhere."""
    vals = ear.to_numpy(dtype=float)
    rows, cols = np.nonzero(np.isfinite(vals))
    order = np.argsort(rows, kind="stable")
    rows, v = rows[order], vals[rows[order], cols[order]]
    lo = np.full(len(ear), np.nan)
    hi = np.full(len(ear), np.nan)
    for t in np.unique(rows):
        a = np.searchsorted(rows, t - lookback + 1, side="left")
        b = np.searchsorted(rows, t, side="right")
        window = v[a:b]
        lo[t], hi[t] = np.quantile(window, [lower, upper])
    return pd.DataFrame({"lower": lo, "upper": hi}, index=ear.index)


def drift_book(ear: pd.DataFrame, valid: pd.DataFrame, long_short: bool,
               hold: int = HOLD, lookback: int = LOOKBACK) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(targets, side)``.

    ``side`` is the held position per date (+1 long, -1 short, 0 none) before
    the eligibility filter; ``targets`` has a row only where the eligible
    book's membership changes (NaN elsewhere = hold)."""
    thr = trailing_thresholds(ear, lookback)
    vals = ear.to_numpy(dtype=float)
    n, m = vals.shape
    side = np.zeros((n, m))
    expiry = np.full(m, -1)       # first row the current position is no longer held
    cur = np.zeros(m)
    hi, lo = thr["upper"].to_numpy(), thr["lower"].to_numpy()
    ok_entry = valid.to_numpy(dtype=bool)
    for t in range(n):
        cur[expiry <= t] = 0.0
        row = vals[t]
        if np.isfinite(hi[t]):
            new_long = np.isfinite(row) & (row > hi[t]) & ok_entry[t]
            new_short = (np.isfinite(row) & (row < lo[t]) & ok_entry[t]) if long_short \
                else np.zeros(m, dtype=bool)
            enter = new_long | new_short
            cur[new_long] = 1.0
            cur[new_short] = -1.0
            expiry[enter] = t + hold
        side[t] = cur

    held = np.where(ok_entry, side, 0.0)
    n_long = (held > 0).sum(axis=1)
    n_short = (held < 0).sum(axis=1)
    long_w = 0.5 if long_short else 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.where(held > 0, long_w / np.maximum(n_long, 1)[:, None], 0.0)
             - np.where(held < 0, 0.5 / np.maximum(n_short, 1)[:, None], 0.0))
    changed = np.zeros(n, dtype=bool)
    changed[1:] = np.any(held[1:] != held[:-1], axis=1)
    changed[0] = np.any(held[0] != 0)
    w[~changed] = np.nan
    targets = pd.DataFrame(w, index=ear.index, columns=ear.columns)
    return targets, pd.DataFrame(side, index=ear.index, columns=ear.columns)


def _synthetic_ear(panel, every: int = 63) -> pd.DataFrame:
    """Offline stand-in: one event per ticker every ``every`` sessions (ticker-
    dependent offset), EAR = 3-day excess return ending that date."""
    rets = panel.returns("cc")
    mkt = rets["SPY"] if "SPY" in rets.columns else rets.mean(axis=1)
    ear3 = rets.sub(mkt, axis=0).rolling(3, min_periods=3).sum()
    pos = np.arange(len(rets))[:, None]
    offs = (np.arange(rets.shape[1]) * 7 % every)[None, :]
    mask = (pos + offs) % every == 0
    out = ear3.where(mask)
    if "SPY" in out.columns:
        out["SPY"] = np.nan
    return out


class _EarningsDriftBase(BaseStrategy):
    default_universe = "sp500_pit"
    requires = ("earnings_ear",)
    defaults: dict = {}
    grid: dict = {}
    reference = ("Brandt, Kishore, Santa-Clara & Venkatachalam (2008) 'Earnings Announcements are Full "
                 "of Surprises'; Bernard & Thomas (1989) 'Post-Earnings-Announcement Drift', "
                 "Journal of Accounting Research")
    long_short = False

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"earnings_ear": _synthetic_ear(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "earnings_ear" not in inputs:
            raise ValueError(f"{self.name} needs inputs['earnings_ear'] from experiments.provider_earnings")
        ear = inputs["earnings_ear"].reindex(index=panel.close.index, columns=panel.close.columns)
        valid = eligible(panel)
        targets, side = drift_book(ear, valid, long_short=self.long_short)
        held = side.where(valid, 0.0)
        diag = {"avg_long_names": float((held > 0).sum(axis=1).mean()),
                "avg_short_names": float((held < 0).sum(axis=1).mean()),
                "n_rebalances": float(targets.notna().any(axis=1).sum())}
        return StrategySignal(targets, diagnostics=diag)


@register_strategy("earnings_drift")
class EarningsDrift(_EarningsDriftBase):
    description = ("Long stocks whose 3-day earnings-announcement excess return (8-K item 2.02) is above "
                   "the trailing-252-session 80th percentile; hold 60 sessions, equal weight.")
    long_short = False


@register_strategy("earnings_drift_ls")
class EarningsDriftLS(_EarningsDriftBase):
    description = ("Long EAR above the trailing 80th percentile, short below the 20th; hold 60 sessions; "
                   "0.5 / 0.5 dollar neutral (an empty leg stays at 0).")
    long_short = True
