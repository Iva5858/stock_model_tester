"""News-regime strategy: a fixed rule on top of an LLM research brief.

An LLM research agent (``trading/deploy/research_agent.py``) reads the
news before the open and again in the afternoon and writes a structured
brief (``data/news_briefs.py``). The agent decides nothing; this rule turns
the brief's numbers into weights, the same way every time (pre-registered
in ``docs/research/PREREGISTRATION_news.md``).

The agent supplies *information*: what is happening and which companies and
industries it helps or hurts. Traditional quant checks decide whether each
candidate is also a sound investment, and the two are combined. Nothing is
bought on the news alone or on the numbers alone.

Rule (pre-registered; s = risk score in [-1, 1], c = confidence in [0, 1]):

* stand_down, or no brief newer than ``stale_days``: all cash.
* exposure E = 0.5 * agent_E + 0.5 * quant_E, where agent_E = clip(0.5 + 0.5*s*c, 0, 1)
  and quant_E = trend * vol: trend = 1 if SPY is above its 200-day average else 0.5;
  vol = min(1, 16% / SPY's 63-day realised volatility).
* stocks (``stock_sleeve`` of E): the agent's names with score * confidence >= 0.2
  that pass the quant check: above their 200-day average, and a quant score >= 0.5,
  where the quant score is the mean cross-sectional percentile (among index members)
  of 12-1 momentum, low 63-day volatility, gross profitability and earnings yield
  (the last two from SEC filings, when available). Ranked by
  0.5 * agent strength + 0.5 * quant score; at most ``max_stocks``, one slot each.
* sectors (``sector_sleeve`` of E): ETFs with agent score >= 0.15 that are above their
  200-day average and in the top half of the 11 sector ETFs by 126-day momentum.
  Ranked by 0.5 * agent score + 0.5 * momentum percentile; at most ``max_sectors``.
* unused slots go to SPY. Long only.

Backtests: there are no historical briefs (an LLM already knows what
happened after any past date, so a backtest of it would be contaminated).
``generate`` therefore emits targets only where briefs exist, and the
strategy is judged on forward paper trading alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, register_strategy


def _pct(x: pd.Series) -> pd.Series:
    x = x.dropna()
    return x.rank(pct=True) if len(x) else x


def quant_view(panel, row: pd.Timestamp, fundamentals: dict | None = None) -> dict:
    """Traditional checks as of the close of ``row`` (data up to that close only)."""
    close = panel.close.loc[:row]
    n = len(close)
    last = close.iloc[-1]
    ret = close.pct_change(fill_method=None).iloc[-64:]
    sma200 = close.iloc[-200:].mean() if n >= 200 else pd.Series(np.nan, index=close.columns)
    above = (last > sma200) | sma200.isna()             # too little history: do not veto on trend
    vol63 = ret.std() * np.sqrt(252)
    mem = panel.membership.loc[row]
    members = [t for t in close.columns if mem.get(t, False) and pd.notna(last[t])]

    parts = []
    if n > 252:
        mom = close.iloc[-22] / close.iloc[-253] - 1     # 12-1 momentum
        parts.append(_pct(mom[members]))
    parts.append(_pct(-vol63[members]))
    for key in ("gross_profitability", "earnings_yield"):
        f = (fundamentals or {}).get(key)
        if f is not None and len(f):
            v = f.loc[:row]
            if len(v):
                parts.append(_pct(v.iloc[-1].reindex(members)))
    stock_score = pd.concat(parts, axis=1).mean(axis=1, skipna=True) if parts else pd.Series(dtype=float)

    etfs = [t for t in close.columns if not mem.get(t, False) and t != "SPY" and pd.notna(last[t])
            and panel.sectors.get(t, "") not in ("", "Index", "Unknown")]
    etf_mom = (close[etfs].iloc[-1] / close[etfs].iloc[-127] - 1) if n > 127 else pd.Series(np.nan, index=etfs)

    spy_trend = 1.0 if ("SPY" not in close or bool(above.get("SPY", True))) else 0.5
    spy_vol = float(vol63.get("SPY", np.nan)) if "SPY" in vol63 else np.nan
    vol_scale = 1.0 if not np.isfinite(spy_vol) or spy_vol <= 0 else min(1.0, 0.16 / spy_vol)
    return {"stock_score": stock_score, "above_sma": above, "etf_pct": _pct(etf_mom),
            "quant_E": spy_trend * vol_scale}


def brief_to_weights(brief: dict, stocks_ok: set[str], etfs_ok: set[str], p: dict,
                     quant: dict | None = None) -> pd.Series:
    """The pre-registered rule: agent information x quant check -> long-only weights (sum <= 1).
    ``quant=None`` (no price history) skips the checks; used only in unit tests."""
    m = brief.get("market", {})
    if m.get("stand_down"):
        return pd.Series(dtype=float)
    s, c = float(m.get("risk_score", 0.0)), float(m.get("confidence", 0.0))
    agent_E = float(np.clip(0.5 + 0.5 * s * c, 0.0, 1.0))
    E = agent_E if quant is None else 0.5 * agent_E + 0.5 * float(quant["quant_E"])
    E = float(np.clip(E, 0.0, 1.0))
    if E <= 0:
        return pd.Series(dtype=float)
    w: dict[str, float] = {}

    cands = []
    for x in brief.get("stocks", []):
        t, strength = x["ticker"], x["score"] * x["confidence"]
        if t not in stocks_ok or strength < p["stock_threshold"]:
            continue
        if quant is not None:
            q = quant["stock_score"].get(t, np.nan)
            if not (pd.notna(q) and q >= p["quant_threshold"] and bool(quant["above_sma"].get(t, False))):
                continue
            cands.append((0.5 * strength + 0.5 * q, t))
        else:
            cands.append((strength, t))
    for _, t in sorted(cands, reverse=True)[: p["max_stocks"]]:
        w[t] = p["stock_sleeve"] * E / p["max_stocks"]

    secs = []
    for k, v in (brief.get("sectors") or {}).items():
        if k not in etfs_ok or v["score"] < p["sector_threshold"]:
            continue
        if quant is not None:
            q = quant["etf_pct"].get(k, np.nan)
            if not (pd.notna(q) and q >= 0.5 and bool(quant["above_sma"].get(k, False))):
                continue
            secs.append((0.5 * v["score"] + 0.5 * q, k))
        else:
            secs.append((v["score"], k))
    for _, k in sorted(secs, reverse=True)[: p["max_sectors"]]:
        w[k] = w.get(k, 0.0) + p["sector_sleeve"] * E / p["max_sectors"]

    w["SPY"] = w.get("SPY", 0.0) + max(E - sum(w.values()), 0.0)
    return pd.Series(w, dtype=float)


@register_strategy("news_regime")
class NewsRegime(BaseStrategy):
    name = "news_regime"
    default_universe = "sp500_etfs"
    description = ("LLM research brief (news, politics, geopolitics) x traditional quant checks "
                   "(trend, momentum, volatility, quality, value): exposure 0-100%, up to 10 stocks "
                   "and 3 sector ETFs that pass both, rest SPY; stand-down = cash")
    reference = ("Lopez-Lira & Tang (2023) 'Can ChatGPT Forecast Stock Price Movements?'; "
                 "Tetlock (2007) 'Giving Content to Investor Sentiment', JF; "
                 "Xiao et al. (2024) TradingAgents (arXiv:2412.20138)")
    requires = ("news_brief", "fundamentals")
    defaults = {"stock_sleeve": 0.4, "sector_sleeve": 0.3, "max_stocks": 10, "stock_threshold": 0.2,
                "quant_threshold": 0.5, "max_sectors": 3, "sector_threshold": 0.15, "stale_days": 3}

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
            w = brief_to_weights(brief, stocks, etfs, self.params,
                                 quant_view(panel, row, (inputs or {}).get("fundamentals")))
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
        w = brief_to_weights(brief, stocks, etfs, self.params,
                             quant_view(panel, row, (inputs or {}).get("fundamentals")))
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
