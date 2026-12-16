"""Short-term trades in volatile stocks after big one-day moves (suite v7).

Pre-registered in ``docs/research/PREREGISTRATION_v7.md``.

* ``vol_reversal``: price only, backtestable. Buy sharp one-day drops in the
  most volatile index members, hold 5 sessions (Chan 2003; Nagel 2012;
  Da, Liu & Schaumburg 2014).
* ``news_movers``: the research agent classifies each big mover as news-driven
  or not; drops without fundamental news are bought for the rebound (5
  sessions), jumps on fundamental news for the drift (10 sessions). Forward
  test only, like ``news_regime``.

Both put unused capital in SPY and are long only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, register_strategy


def big_moves(close: pd.DataFrame, ok: pd.DataFrame, vol_window: int = 63, top_vol: float = 0.3,
              min_move: float = 0.04, k_sigma: float = 2.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardised one-day moves of volatile eligible names that clear the bar.

    Returns (z, sigma): z = r / sigma where |r| >= max(min_move, k_sigma * sigma)
    and the name is in the top ``top_vol`` of eligible names by volatility
    (measured through the previous close), else NaN."""
    ret = close.pct_change(fill_method=None)
    sigma = ret.rolling(vol_window, min_periods=vol_window - 3).std().shift(1)
    volatile = sigma.where(ok).rank(axis=1, pct=True) >= 1 - top_vol
    bar = np.maximum(min_move, k_sigma * sigma)
    hit = (ret.abs() >= bar) & volatile & ok
    return (ret / sigma).where(hit), sigma


@register_strategy("vol_reversal")
class VolReversal(BaseStrategy):
    name = "vol_reversal"
    description = ("Buy one-day drops of at least max(4%, 2.5 sigma) in the most volatile 30% of "
                   "S&P 500 members; hold 5 sessions, 5% each, at most 20; rest in SPY")
    reference = ("Chan (2003) 'Stock price reaction to news and no-news', JFE; Nagel (2012) "
                 "'Evaporating liquidity', RFS; Da, Liu & Schaumburg (2014) 'A closer look at the "
                 "short-term return reversal', MS")
    defaults = {"hold": 5, "slot": 0.05, "max_names": 20, "top_vol": 0.3, "min_move": 0.04,
                "k_sigma": 2.5, "vol_window": 63}
    grid = {"hold": [3, 5, 10], "k_sigma": [2.0, 2.5, 3.0]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        ok = eligible(panel)
        z, _ = big_moves(panel.close, ok, p["vol_window"], p["top_vol"], p["min_move"], p["k_sigma"])
        drops = z.where(z < 0)
        active = drops.rolling(p["hold"], min_periods=1).min()          # most negative drop in the window
        active = active.where(ok)
        keep = active.notna() & (active.rank(axis=1, method="first") <= p["max_names"])
        w = keep.astype(float) * p["slot"]
        if "SPY" in w.columns:
            w["SPY"] = (1.0 - w.drop(columns="SPY").sum(axis=1)).clip(lower=0.0)
        changed = keep.ne(keep.shift(1)).any(axis=1)
        changed.iloc[: p["vol_window"]] = False
        first = keep.index[p["vol_window"]] if len(keep) > p["vol_window"] else None
        if first is not None:
            changed.loc[first] = True                                    # initial SPY position
        targets = w.where(changed, np.nan)
        return StrategySignal(targets=targets,
                              diagnostics={"events": int(drops.notna().sum().sum()),
                                           "avg_names": float(keep.sum(axis=1).mean())})


@register_strategy("news_movers")
class NewsMovers(BaseStrategy):
    name = "news_movers"
    default_universe = "sp500_etfs"
    description = ("Research agent classifies big one-day movers in volatile S&P names: drops "
                   "without fundamental news -> buy for the rebound (5 sessions); jumps on "
                   "fundamental news -> buy for the drift (10 sessions); rest in SPY")
    reference = ("Chan (2003) 'Stock price reaction to news and no-news', JFE; "
                 "Lopez-Lira & Tang (2023)")
    requires = ("news_brief",)
    defaults = {"hold_reversal": 5, "hold_drift": 10, "slot": 0.05, "max_names": 20, "stale_days": 3}

    @staticmethod
    def _frame(inputs) -> pd.DataFrame:
        f = (inputs or {}).get("news_brief")
        if f is None or len(f) == 0:
            return pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([]))
        return f.sort_index()

    def picks(self, frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, str, str]]:
        """(brief time, ticker, bucket) for every classification still inside its hold.
        ``sessions``: closes known at decision time; a pick from a brief on day D has
        been held for the number of those closes on or after D."""
        out = []
        for t, b in frame["brief"].items():
            for m in b.get("movers") or []:
                if m.get("move", 0) < 0 and not m.get("fundamental", True):
                    bucket, hold = "reversal", self.params["hold_reversal"]
                elif m.get("move", 0) > 0 and m.get("fundamental") and m.get("expected") == "drift":
                    bucket, hold = "drift", self.params["hold_drift"]
                else:
                    continue
                held = int((sessions >= t.normalize()).sum())
                if held < hold:
                    out.append((t, m["ticker"], bucket))
        return out

    def _weights(self, frame: pd.DataFrame, panel, row: pd.Timestamp) -> pd.Series:
        last = frame["brief"].iloc[-1]
        if (last.get("market") or {}).get("stand_down"):
            return pd.Series(dtype=float)
        sessions = panel.close.index[panel.close.index <= row]
        px, mem = panel.close.loc[row], panel.membership.loc[row]
        chosen: list[str] = []
        for t, tick, _ in sorted(self.picks(frame, sessions), key=lambda x: x[0], reverse=True):
            if tick in chosen or not mem.get(tick, False) or pd.isna(px.get(tick)):
                continue
            chosen.append(tick)
            if len(chosen) >= self.params["max_names"]:
                break
        w = pd.Series(self.params["slot"], index=chosen, dtype=float)
        w["SPY"] = max(1.0 - w.sum(), 0.0)
        return w

    def generate(self, panel, inputs=None) -> StrategySignal:
        idx = panel.close.index
        targets = pd.DataFrame(np.nan, index=idx, columns=panel.close.columns)
        frame = self._frame(inputs)
        for t in frame.index:
            pos = idx.searchsorted(pd.Timestamp(t.date()), side="left") - 1
            if pos < 0:
                continue
            row = idx[pos]
            w = self._weights(frame[frame.index <= t], panel, row)
            targets.loc[row] = 0.0
            if len(w):
                targets.loc[row, w.index] = w.values
        return StrategySignal(targets=targets, diagnostics={"briefs": len(frame)})

    def live_snapshot(self, panel, inputs, now: pd.Timestamp) -> tuple[pd.Series, pd.Timestamp]:
        frame = self._frame(inputs)
        frame = frame[frame.index <= now]
        cash = pd.Series(0.0, index=["SPY"])
        if frame.empty or (now - frame.index[-1]) > pd.Timedelta(days=self.params["stale_days"]):
            return cash, now.normalize()
        w = self._weights(frame, panel, panel.close.index[-1])
        return (w if len(w) else cash), frame.index[-1]

    @classmethod
    def example_inputs(cls, panel) -> dict:
        """Fake briefs from prices up to each date: yesterday's biggest volatile
        movers, 'no news' on odd days, written 06:00 the next calendar day."""
        z, _ = big_moves(panel.close, eligible(panel, min_history=60))
        rows = []
        for i, d in enumerate(panel.close.index[70::3]):
            zz = z.loc[d].dropna()
            movers = [{"ticker": t, "move": float(np.sign(v)) * 0.06, "fundamental": bool(i % 2),
                       "expected": "drift" if i % 2 else "reversal"} for t, v in zz.head(6).items()]
            rows.append((d + pd.Timedelta(hours=30), {"market": {"stand_down": False}, "movers": movers}))
        if not rows:
            return {"news_brief": pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([]))}
        return {"news_brief": pd.DataFrame({"brief": [r[1] for r in rows]},
                                           index=pd.DatetimeIndex([r[0] for r in rows]))}
