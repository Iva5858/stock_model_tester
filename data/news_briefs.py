"""Daily market-research briefs written by the research agent.

A brief is a structured JSON record of what an LLM research agent read
before the open (``morning``) or in the afternoon (``midday``): market
risk tone, sector and single-stock views, events, a classification of
yesterday's big movers, and a running watchlist of themes across horizons
(daily / weekly / monthly / yearly).

The agent only *reports*; every trading decision is a fixed rule in
``strategy/library/news_regime.py`` or ``strategy/library/short_term.py``. Briefs live as one file per run in
``data/research/briefs/`` and are the forward, out-of-sample record:
an LLM cannot be honestly backtested (it already knows what happened
after its training data), so only briefs written in real time count.

This module validates and normalises briefs (numbers clipped to their
ranges, unknown fields dropped) and loads them. It imports nothing from
the project.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

BRIEF_DIR = Path("data/research/briefs")
REPORT_DIR = Path("data/research/reports")
WATCHLIST_FILE = Path("data/research/watchlist.json")

SECTOR_ETFS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
HORIZONS = ["daily", "weekly", "monthly", "yearly"]
STATUSES = ["new", "ongoing", "escalating", "fading", "resolved", "dropped"]
KINDS = ["morning", "midday"]
MOVER_CATEGORIES = ["earnings", "guidance", "m&a", "regulatory_legal", "product", "management",
                    "analyst", "macro_sector", "no_news", "other"]

_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,6}$")

# JSON Schema handed to the agent (``claude -p --json-schema``) so its answer
# is machine-readable. Keep it in step with ``normalise``.
BRIEF_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["market", "sectors", "stocks", "movers", "watchlist", "events", "report_markdown",
                 "sources"],
    "properties": {
        "market": {
            "type": "object",
            "additionalProperties": False,
            "required": ["risk_score", "confidence", "stand_down", "stand_down_reason", "summary"],
            "properties": {
                "risk_score": {"type": "number", "minimum": -1, "maximum": 1,
                               "description": "-1 = strongly risk-off, 0 = neutral, +1 = strongly risk-on, "
                                              "for US equities over the next 1-5 sessions"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "stand_down": {"type": "boolean",
                               "description": "true only if conditions are too unclear or dangerous to hold "
                                              "any equity risk today (e.g. a market-wide shock in progress)"},
                "stand_down_reason": {"type": "string"},
                "summary": {"type": "string", "description": "3-6 sentences"},
            },
        },
        "sectors": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["etf", "score", "reason"],
                "properties": {"etf": {"type": "string", "enum": SECTOR_ETFS},
                               "score": {"type": "number", "minimum": -1, "maximum": 1},
                               "reason": {"type": "string"}},
            },
        },
        "stocks": {
            "type": "array", "maxItems": 25,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["ticker", "score", "confidence", "horizon", "catalyst"],
                "properties": {"ticker": {"type": "string"},
                               "score": {"type": "number", "minimum": -1, "maximum": 1},
                               "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                               "horizon": {"type": "string", "enum": HORIZONS},
                               "catalyst": {"type": "string"}},
            },
        },
        "movers": {
            "type": "array",
            "description": "one entry for EVERY ticker in the movers list you were given (empty if none)",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["ticker", "news_driven", "fundamental", "category", "expected", "note"],
                "properties": {"ticker": {"type": "string"},
                               "news_driven": {"type": "boolean",
                                               "description": "a specific, dated news item explains the move"},
                               "fundamental": {"type": "boolean",
                                               "description": "the news changes the company's cash flows or risk "
                                                             "(earnings, guidance, M&A, regulatory/legal, product, "
                                                             "management); false for no news, sector or macro "
                                                             "sympathy moves, analyst notes or flows"},
                               "category": {"type": "string", "enum": MOVER_CATEGORIES},
                               "expected": {"type": "string", "enum": ["reversal", "drift", "unclear"]},
                               "note": {"type": "string"}},
            },
        },
        "watchlist": {
            "type": "array",
            "description": "every theme being tracked, carried over from the previous watchlist and updated",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["id", "theme", "horizon", "status", "first_seen", "update", "affects"],
                "properties": {"id": {"type": "string", "description": "short stable slug, reuse existing ids"},
                               "theme": {"type": "string"},
                               "horizon": {"type": "string", "enum": HORIZONS},
                               "status": {"type": "string", "enum": STATUSES},
                               "first_seen": {"type": "string", "description": "YYYY-MM-DD"},
                               "update": {"type": "string"},
                               "affects": {"type": "array", "items": {"type": "string"}}},
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["when", "what", "importance"],
                "properties": {"when": {"type": "string"}, "what": {"type": "string"},
                               "importance": {"type": "string", "enum": ["low", "medium", "high"]}},
            },
        },
        "report_markdown": {"type": "string",
                            "description": "the full detailed report in Markdown"},
        "sources": {
            "type": "array",
            "items": {"type": "object", "additionalProperties": False, "required": ["title", "url"],
                      "properties": {"title": {"type": "string"}, "url": {"type": "string"}}},
        },
    },
}


def _num(x, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:                                       # NaN
        return default
    return min(max(v, lo), hi)


def _str(x, n: int = 2000) -> str:
    return str(x)[:n] if x is not None else ""


def normalise(raw: dict, *, date: str, kind: str, generated_at: str, model: str,
              movers_input: list[dict] | None = None) -> dict:
    """Validate an agent answer into a brief. Bad values are clipped or dropped,
    never trusted: the trading rule only ever sees numbers in their ranges."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    m = raw.get("market") or {}
    sectors = {}
    for s in raw.get("sectors") or []:
        etf = str(s.get("etf", "")).upper()
        if etf in SECTOR_ETFS:
            sectors[etf] = {"score": _num(s.get("score"), -1, 1), "reason": _str(s.get("reason"), 500)}
    stocks, seen = [], set()
    for s in raw.get("stocks") or []:
        t = str(s.get("ticker", "")).upper().strip().replace(".", "-")
        if not _TICKER.match(t) or t in seen or t in SECTOR_ETFS or t == "SPY":
            continue
        seen.add(t)
        stocks.append({"ticker": t, "score": _num(s.get("score"), -1, 1),
                       "confidence": _num(s.get("confidence"), 0, 1),
                       "horizon": s.get("horizon") if s.get("horizon") in HORIZONS else "daily",
                       "catalyst": _str(s.get("catalyst"), 500)})
    given = {m["ticker"]: m for m in (movers_input or [])}
    movers, seen_m = [], set()
    for x in raw.get("movers") or []:
        t = str(x.get("ticker", "")).upper().strip().replace(".", "-")
        if t not in given or t in seen_m:              # only names we supplied; the move is ours, not the agent's
            continue
        seen_m.add(t)
        movers.append({"ticker": t, "move": float(given[t]["move"]), "sigma": float(given[t].get("sigma", 0.0)),
                       "news_driven": bool(x.get("news_driven", False)),
                       "fundamental": bool(x.get("fundamental", False)),
                       "category": x.get("category") if x.get("category") in MOVER_CATEGORIES else "other",
                       "expected": x.get("expected") if x.get("expected") in ("reversal", "drift", "unclear")
                       else "unclear",
                       "note": _str(x.get("note"), 400)})
    watch = []
    for w in raw.get("watchlist") or []:
        if not w.get("id"):
            continue
        watch.append({"id": _str(w["id"], 60), "theme": _str(w.get("theme"), 300),
                      "horizon": w.get("horizon") if w.get("horizon") in HORIZONS else "monthly",
                      "status": w.get("status") if w.get("status") in STATUSES else "ongoing",
                      "first_seen": _str(w.get("first_seen") or date, 10),
                      "update": _str(w.get("update"), 800),
                      "affects": [_str(a, 20) for a in (w.get("affects") or [])][:20]})
    return {
        "schema_version": 1, "date": date, "kind": kind, "generated_at": generated_at, "model": model,
        "market": {"risk_score": _num(m.get("risk_score"), -1, 1),
                   "confidence": _num(m.get("confidence"), 0, 1),
                   "stand_down": bool(m.get("stand_down", False)),
                   "stand_down_reason": _str(m.get("stand_down_reason"), 500),
                   "summary": _str(m.get("summary"), 3000)},
        "sectors": sectors,
        "stocks": stocks[:25],
        "movers": movers,
        "watchlist": watch[:60],
        "events": [{"when": _str(e.get("when"), 60), "what": _str(e.get("what"), 300),
                    "importance": e.get("importance") if e.get("importance") in ("low", "medium", "high") else "low"}
                   for e in (raw.get("events") or [])][:30],
        "sources": [{"title": _str(s.get("title"), 200), "url": _str(s.get("url"), 500)}
                    for s in (raw.get("sources") or [])][:60],
    }


def brief_path(date: str, kind: str, root: Path = BRIEF_DIR) -> Path:
    return Path(root) / f"{date}_{kind}.json"


def save_brief(brief: dict, report_md: str = "", root: Path = BRIEF_DIR,
               report_root: Path = REPORT_DIR) -> Path:
    p = brief_path(brief["date"], brief["kind"], root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(brief, indent=1))
    tmp.replace(p)
    if report_md:
        r = Path(report_root) / f"{brief['date']}_{brief['kind']}.md"
        r.parent.mkdir(parents=True, exist_ok=True)
        r.write_text(report_md)
    return p


def load_briefs(root: Path = BRIEF_DIR) -> list[dict]:
    """Every saved brief, oldest first (by ``generated_at``)."""
    out = []
    for p in sorted(Path(root).glob("*.json")):
        try:
            b = json.loads(p.read_text())
        except Exception:
            continue
        if b.get("schema_version") == 1 and b.get("generated_at"):
            out.append(b)
    return sorted(out, key=lambda b: b["generated_at"])


def briefs_frame(briefs: list[dict]) -> pd.DataFrame:
    """One row per brief, indexed by its (naive, US/Eastern) generation time."""
    if not briefs:
        return pd.DataFrame(columns=["brief"], index=pd.DatetimeIndex([], name="generated_at"))
    idx = pd.DatetimeIndex([pd.Timestamp(b["generated_at"]) for b in briefs], name="generated_at")
    return pd.DataFrame({"brief": briefs}, index=idx).sort_index()


def load_watchlist(path: Path = WATCHLIST_FILE) -> list[dict]:
    if Path(path).exists():
        try:
            return json.loads(Path(path).read_text())
        except Exception:
            return []
    return []


def save_watchlist(items: list[dict], path: Path = WATCHLIST_FILE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1))
    tmp.replace(path)
