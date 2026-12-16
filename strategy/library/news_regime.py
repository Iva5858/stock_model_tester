"""News-regime strategy: a fixed rule on top of an LLM research brief.

An LLM research agent (``trading/deploy/research_agent.py``) reads the
news before the open and again in the afternoon and writes a structured
brief (``data/news_briefs.py``). The agent decides nothing; this rule turns
the brief's numbers into weights, the same way every time (pre-registered
in ``docs/research/PREREGISTRATION_news.md``).

Rule, given risk score s in [-1, 1] and confidence c in [0, 1]:

* stand_down, or no brief newer than ``stale_days``: all cash.
* equity exposure E = clip(base + slope * s * c, 0, 1).
* of E: ``stock_sleeve`` goes to single stocks, ``sector_sleeve`` to sector
  ETFs, the rest to SPY.
* stocks: names with score * confidence >= ``stock_threshold`` that are
  index members with a price, best first, at most ``max_stocks``; each gets
  stock_sleeve * E / max_stocks (so one name never gets the whole sleeve).
* sectors: ETFs with score >= ``sector_threshold``, best first, at most
  ``max_sectors``; each gets sector_sleeve * E / max_sectors.
* whatever the stock and sector slots leave unused goes to SPY. Long only.

Backtests: there are no historical briefs (an LLM already knows what
happened after any past date, so a backtest of it would be contaminated).
``generate`` therefore emits targets only where briefs exist, and the
strategy is judged on forward paper trading alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, register_strategy


def brief_to_weights(brief: dict, stocks_ok: set[str], etfs_ok: set[str], p: dict) -> pd.Series:
    """The pre-registered rule: one brief -> long-only weights summing to <= 1."""
    m = brief.get("market", {})
    if m.get("stand_down"):
        return pd.Series(dtype=float)
    s, c = float(m.get("risk_score", 0.0)), float(m.get("confidence", 0.0))
    E = float(np.clip(p["base"] + p["slope"] * s * c, 0.0, 1.0))
    w: dict[str, float] = {}
    if E <= 0:
        return pd.Series(dtype=float)

    picks = sorted(((x["score"] * x["confidence"], x["ticker"]) for x in brief.get("stocks", [])
                    if x["ticker"] in stocks_ok and x["score"] * x["confidence"] >= p["stock_threshold"]),
                   reverse=True)[: p["max_stocks"]]
    per_stock = p["stock_sleeve"] * E / p["max_stocks"]
    for _, t in picks:
        w[t] = per_stock

    secs = sorted(((v["score"], k) for k, v in (brief.get("sectors") or {}).items()
                   if k in etfs_ok and v["score"] >= p["sector_threshold"]), reverse=True)[: p["max_sectors"]]
    per_sector = p["sector_sleeve"] * E / p["max_sectors"]
    for _, k in secs:
        w[k] = w.get(k, 0.0) + per_sector

    w["SPY"] = w.get("SPY", 0.0) + max(E - sum(w.values()), 0.0)
    return pd.Series(w, dtype=float)


@register_strategy("news_regime")
class NewsRegime(BaseStrategy):
    name = "news_regime"
    default_universe = "sp500_etfs"
    description = ("LLM research brief (risk tone, sectors, single stocks) -> fixed rule: exposure "
                   "0-100%, up to 10 stocks and 3 sector ETFs, rest SPY; stand-down = cash")
    reference = ("Lopez-Lira & Tang (2023) 'Can ChatGPT Forecast Stock Price Movements?'; "
                 "Tetlock (2007) 'Giving Content to Investor Sentiment', JF; "
                 "Xiao et al. (2024) TradingAgents (arXiv:2412.20138)")
    requires = ("news_brief",)
    defaults = {"base": 0.5, "slope": 0.5, "stock_sleeve": 0.4, "sector_sleeve": 0.3,
                "max_stocks": 10, "stock_threshold": 0.4, "max_sectors": 3,
                "sector_threshold": 0.3, "stale_days": 3}

    # ── helpers ────────────────────────────────────────────────────────────
    @staticmethod
    def _tradable(panel, row: pd.Timestamp) -> tuple[set[str], set[str]]:
        px = panel.close.loc[row]
        mem = panel.membership.loc[row]
        stocks = {t for t in px.index if mem.get(t, False) and pd.notna(px[t])}
        etfs = {t for t in px.index if not mem.get(t, False) and t != "SPY" and pd.notna(px[t])
                and panel.sectors.get(t, "") not in ("", "Index", "Unknown")}
        return stocks, etfs

    @staticmethod
    def _frame(inputs) -> pd.DataFrame:
        f = (inputs or {}).get("news_brief")
        if f is None or len(f) == 0:
            return pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([]))
        return f.sort_index()

    # ── backtest path ──────────────────────────────────────────────────────
    def generate(self, panel, inputs=None) -> StrategySignal:
        """A brief written at time t can first be traded at the close of t's
        day; with the engine's one-session lag that is the row of the last
        session strictly before t's date. A later brief replaces an earlier
        one mapped to the same row."""
        idx = panel.close.index
        targets = pd.DataFrame(np.nan, index=idx, columns=panel.close.columns)
        frame = self._frame(inputs)
        used = 0
        for t, brief in frame["brief"].items():
            pos = idx.searchsorted(pd.Timestamp(t.date()), side="left") - 1
            if pos < 0:
                continue
            row = idx[pos]
            stocks, etfs = self._tradable(panel, row)
            w = brief_to_weights(brief, stocks, etfs, self.params)
            targets.loc[row] = 0.0
            if len(w):
                targets.loc[row, w.index] = w.values
            used += 1
        return StrategySignal(targets=targets, diagnostics={"briefs_used": used})

    # ── live path (used by trading/deploy/signals.py) ──────────────────────
    def live_snapshot(self, panel, inputs, now: pd.Timestamp) -> tuple[pd.Series, pd.Timestamp]:
        """Weights from the newest brief written at or before ``now`` (US/Eastern,
        naive), and the time that decision was made. A missing or stale brief
        means cash, decided at the start of today (so it trades once)."""
        frame = self._frame(inputs)
        frame = frame[frame.index <= now]
        row = panel.close.index[-1]
        cash = pd.Series(0.0, index=["SPY"])
        if frame.empty:
            return cash, now.normalize()
        t, brief = frame.index[-1], frame["brief"].iloc[-1]
        if (now - t) > pd.Timedelta(days=self.params["stale_days"]):
            return cash, now.normalize()
        stocks, etfs = self._tradable(panel, row)
        w = brief_to_weights(brief, stocks, etfs, self.params)
        return (w if len(w) else cash), t

    # ── synthetic briefs for the look-ahead test ───────────────────────────
    @classmethod
    def example_inputs(cls, panel) -> dict:
        """Fake briefs built from prices up to each date only: tone from SPY's
        20-day return, stocks from 20-day momentum among members, written at
        06:00 the next calendar day."""
        close = panel.close
        mom = close.pct_change(20, fill_method=None)
        rows = []
        for d in close.index[25::5]:
            spy = mom.at[d, "SPY"] if "SPY" in mom.columns else 0.0
            members = [t for t in close.columns if panel.membership.at[d, t] and pd.notna(mom.at[d, t])]
            top = mom.loc[d, members].sort_values(ascending=False).head(5)
            brief = {"market": {"risk_score": float(np.clip(np.nan_to_num(spy) * 10, -1, 1)),
                                "confidence": 0.8, "stand_down": bool(np.nan_to_num(spy) < -0.08)},
                     "sectors": {}, "stocks": [{"ticker": t, "score": 0.9, "confidence": 0.9}
                                               for t in top.index]}
            rows.append((d + pd.Timedelta(hours=30), brief))
        if not rows:
            return {"news_brief": pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([]))}
        idx = pd.DatetimeIndex([r[0] for r in rows])
        return {"news_brief": pd.DataFrame({"brief": [r[1] for r in rows]}, index=idx)}
