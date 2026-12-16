"""Daily market-research agent: reads the news, writes a structured brief.

    python -m trading.deploy.research_agent run --kind auto      # scheduler: runs whatever is due
    python -m trading.deploy.research_agent run --kind morning --force
    python -m trading.deploy.research_agent show                  # latest brief + watchlist

Runs Claude Code headless (``claude -p``) on this Mac's logged-in Claude
subscription, with web search and web fetch only (no shell, no file edits),
and a JSON schema so the answer is machine-readable. Two runs per trading day:

* ``morning`` (from 05:45 ET): overnight markets, futures, global news,
  today's calendar and earnings; traded at the open.
* ``midday`` (from 13:45 ET): what changed since the morning; traded at the close.

The agent keeps a running watchlist (``data/research/watchlist.json``) of
themes across horizons (daily / weekly / monthly / yearly): it is shown the
previous watchlist and recent briefs every run, so it tracks what it has been
watching for months, what is new, and what has resolved.

Since prompt v3 it also classifies the previous session's big movers in
volatile S&P names (news or no news, drift or reversal expected).

The agent decides nothing. Fixed, pre-registered rules turn the brief into
weights: ``news_regime`` (``strategy/library/news_regime.py``) and
``news_movers`` (``strategy/library/short_term.py``).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from data.news_briefs import (BRIEF_SCHEMA, HORIZONS, SECTOR_ETFS, brief_path,  # noqa: E402
                              load_briefs, load_watchlist, normalise, save_brief, save_watchlist)

log = logging.getLogger("research")
WORKDIR = Path("data/research/.agent_workspace")       # empty cwd: no project files in the agent's context
DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = 3            # 1: first brief (2026-12-16 midday); 2: politics/geopolitics explicit; 3: movers
WINDOWS = {"morning": (dt.time(5, 45), dt.time(9, 0)),   # ET; must finish before the pre-open orders
           "midday": (dt.time(13, 45), dt.time(14, 55))}  # ET; before the pre-close window

SYSTEM_BRIEF = """You are the research analyst for a small, systematic US equity paper-trading account.
You do NOT trade and you do NOT recommend position sizes. A fixed rule converts your numbers into
positions, so your job is calibrated information: say what you found, how sure you are, and why.

Use web search and web fetch to research, as of right now. Markets move on far more than company
news, so cover ALL of these, not just stocks:
- Markets: US index futures and the overnight session; Asia and Europe; rates and the yield curve,
  the dollar, oil, gas, gold, copper, crypto, VIX, credit spreads.
- US politics and government: the White House and executive orders, Congress (budget, debt
  ceiling, shutdown risk, major bills), tariffs and trade actions, sanctions and export controls,
  antitrust and other regulation, court rulings, investigations, appointments (Fed, Treasury, SEC),
  elections, polls and campaign promises with market consequences.
- Geopolitics: wars and military escalation or de-escalation, US-China relations (Taiwan, chips,
  rare earths), Russia/Ukraine, the Middle East and shipping lanes, OPEC+, sanctions, coups,
  terrorism, cyberattacks on infrastructure, foreign elections and political crises.
- Global macro and central banks: Fed, ECB, BoJ, BoE, PBoC decisions and speeches; inflation,
  jobs, growth and PMI data released or due; sovereign debt stress; currency interventions.
- Supply chains, commodities and shocks: energy supply, food, shipping, strikes, natural disasters,
  pandemics or public-health events, major technology shifts (e.g. AI) and their winners and losers.
- Company news for S&P 500 constituents: earnings (results and guidance), M&A, regulation,
  management changes, analyst moves, product events, litigation.
- Today's and this week's calendar: data releases, central-bank meetings and speakers, earnings,
  Treasury auctions, option expiries, political deadlines, summits and votes.
- Sentiment: how investors and the financial press are positioned and what they fear.
For every political, geopolitical or macro development, trace the transmission: which sectors and
which S&P 500 companies win or lose (e.g. tariffs -> importers, retailers, autos; Middle East
escalation -> oil, airlines, defense; a chip export ban -> semiconductors), and reflect it in the
sector and stock scores and the watchlist.

Scoring rules (be calibrated; most days are close to neutral):
- market.risk_score in [-1, 1] is your view of US large-cap equities over the next 1-5 sessions;
  market.confidence in [0, 1] is how sure you are. 0.3+ confidence needs concrete evidence.
- market.stand_down = true only for a genuine market-wide shock in progress or imminent
  (e.g. crash conditions, a major war escalation, a financial-system event). It moves the account to cash.
- sectors: score every one of the 11 SPDR sector ETFs (XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY).
- stocks: up to 25 S&P 500 constituents with a specific, dated catalyst. Use exchange tickers
  (BRK-B style for class shares). Negative scores are allowed (the account is long-only, so a
  negative score only keeps the name out). Only score a stock if you found news about it today or
  it is on the watchlist; never pad the list.
- movers: you are given a list of today's or yesterday's big one-day movers among the most volatile
  S&P 500 names (computed from prices). For EVERY one, find out why it moved and classify it:
  news_driven (a specific dated news item explains it), fundamental (that news changes the company's
  cash flows or risk: earnings, guidance, M&A, regulatory/legal, product, management; NOT sector or
  macro sympathy, analyst notes, index flows or no news), category, and expected (reversal if the
  move looks like an overreaction or flow without lasting information; drift if new fundamental
  information is likely not fully priced; otherwise unclear). Do not guess: if you find no news,
  say news_driven=false, category=no_news.
- watchlist: carry forward EVERY item of the previous watchlist (same id), updating its status
  (new / ongoing / escalating / fading / resolved / dropped) and a one-line update; add new themes.
  Cover all horizons: daily (today), weekly, monthly, yearly (structural: AI capex, rates regime,
  elections, demographics, ...). Mark items resolved or dropped rather than deleting them; items
  resolved or dropped for more than 30 days may be removed.
- report_markdown: the full detailed report, with sections: Overnight & futures; US politics &
  policy; Geopolitics & world events; Global macro & central banks; Commodities & supply chains;
  Sector views; Single-stock catalysts; Calendar; Watchlist by horizon
  (what is new, what is escalating, what resolved, what you have stopped watching); Risks to this
  view. Cite sources inline. Be specific: numbers, dates, names.
- sources: every page you relied on.
Never invent news, numbers or sources. If you could not verify something, say so in the report."""


def _now_et() -> dt.datetime:
    from trading.live.calendar import now_et
    return now_et()


def _is_session(day: dt.date) -> bool:
    from trading.live.calendar import is_session
    return is_session(day)


def due_kind(now: dt.datetime, root: Path | None = None) -> str | None:
    """Which run is due at ``now`` (naive US/Eastern), or None."""
    if not _is_session(now.date()):
        return None
    for kind, (start, end) in WINDOWS.items():
        exists = brief_path(str(now.date()), kind, root) if root else brief_path(str(now.date()), kind)
        if start <= now.time() < end and not exists.exists():
            return kind
    return None


def _holdings(account: str | None) -> list[str]:
    if not account:
        return []
    p = Path("trading/state") / account / "state.json"
    try:
        pos = json.loads(p.read_text()).get("positions_after_close") or {}
        return sorted(k for k, v in pos.items() if v)
    except Exception:
        return []


def compute_movers(kind: str, now: dt.datetime, max_each: int = 15) -> list[dict]:
    """Big one-day moves among volatile S&P 500 names, by code (not by the agent).
    Morning: the previous session's close-to-close move. Midday: live price vs the
    previous close (Alpaca market data). Same bar as ``vol_reversal``."""
    import pandas as pd
    import yfinance as yf
    from data.universe import latest_snapshot
    from strategy.library.short_term import big_moves
    tickers = pd.read_csv(latest_snapshot())["ticker"].tolist()
    raw = yf.download(tickers, start=str(now.date() - dt.timedelta(days=130)), end=str(now.date()),
                      auto_adjust=True, progress=False)["Close"]
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None)
    close = raw[raw.index.date < now.date()].dropna(how="all")
    if kind == "midday":
        from trading.live import get_broker_class
        live = get_broker_class("alpaca")(mode="paper").latest_prices(list(close.columns))
        close.loc[pd.Timestamp(now.date())] = pd.Series(live, dtype=float).reindex(close.columns)
    ok = close.notna() & (close.notna().rolling(60, min_periods=60).sum() >= 57)
    z, sigma = big_moves(close, ok)
    zl, ret = z.iloc[-1].dropna(), close.pct_change(fill_method=None).iloc[-1]
    downs = zl[zl < 0].sort_values().head(max_each)
    ups = zl[zl > 0].sort_values(ascending=False).head(max_each)
    return [{"ticker": t, "move": round(float(ret[t]), 4), "sigma": round(float(sigma.iloc[-1][t]), 4),
             "z": round(float(v), 2)} for t, v in list(downs.items()) + list(ups.items())]


def build_prompt(kind: str, now: dt.datetime, watchlist: list[dict], recent: list[dict],
                 holdings: list[str], movers: list[dict] | None = None) -> str:
    recent_lines = []
    for b in recent[-6:]:
        m = b["market"]
        recent_lines.append(f"- {b['generated_at']} ({b['kind']}): risk {m['risk_score']:+.2f} "
                            f"conf {m['confidence']:.2f}{' STAND-DOWN' if m['stand_down'] else ''}: "
                            f"{m['summary'][:400]}")
    focus = ("MORNING brief, written before the US open: cover everything since yesterday's close "
             "(overnight, Asia, Europe, futures, pre-market movers, today's calendar)."
             if kind == "morning" else
             "MIDDAY update, written in the US afternoon: what changed since this morning's brief "
             "(intraday moves, new headlines, data released, earnings, Fed speakers). Re-score "
             "everything for the close; keep the full report format but focus on changes.")
    return "\n\n".join([
        SYSTEM_BRIEF,
        f"Current time: {now:%A %Y-%m-%d %H:%M} US/Eastern. This is the {focus}",
        "Previous watchlist (carry every item forward with the same id):\n"
        + (json.dumps(watchlist, indent=1) if watchlist else "(empty: this is the first run; build it)"),
        "Recent briefs (most recent last):\n" + ("\n".join(recent_lines) if recent_lines else "(none yet)"),
        "Currently held by the account: " + (", ".join(holdings) if holdings else "nothing"),
        ("Big movers to classify (" + ("previous session" if kind == "morning" else "today so far")
         + "; move, daily volatility):\n" + "\n".join(
             f"- {m['ticker']}: {m['move']:+.1%} ({m['z']:+.1f} sigma)" for m in movers)
         if movers else "Big movers to classify: none today (return an empty movers list)."),
        f"Horizons: {', '.join(HORIZONS)}. Sector ETFs: {', '.join(SECTOR_ETFS)}.",
        "Answer with the JSON object only, matching the schema.",
    ])


def call_claude(prompt: str, model: str = DEFAULT_MODEL, timeout_s: int = 1800,
                claude_bin: str | None = None) -> tuple[dict, dict]:
    """Run ``claude -p`` headless; return (structured answer, run metadata)."""
    exe = claude_bin or shutil.which("claude") or str(Path.home() / ".local/bin/claude")
    WORKDIR.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-p", prompt, "--model", model, "--output-format", "json",
           "--json-schema", json.dumps(BRIEF_SCHEMA),
           "--allowedTools", "WebSearch", "WebFetch",
           "--disallowedTools", "Bash", "Edit", "Write", "NotebookEdit", "Agent",
           "--permission-mode", "dontAsk"]
    proc = subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[-500:] or proc.stdout[-500:]}")
    out = json.loads(proc.stdout)
    if out.get("is_error") or out.get("subtype") != "success":
        raise RuntimeError(f"claude run failed: {out.get('subtype')} {str(out.get('result'))[:300]}")
    answer = out.get("structured_output")
    if not isinstance(answer, dict):
        answer = json.loads(out.get("result") or "{}")
    usage = out.get("usage") or {}
    meta = {"duration_s": round((out.get("duration_ms") or 0) / 1000), "num_turns": out.get("num_turns"),
            "web_searches": (usage.get("server_tool_use") or {}).get("web_search_requests"),
            "notional_cost_usd": out.get("total_cost_usd")}
    return answer, meta


def merge_watchlist(old: list[dict], new: list[dict], today: dt.date) -> list[dict]:
    """The agent's watchlist wins, but an old item it forgot is kept (marked
    unchanged), so a long-running theme cannot vanish by omission. Items
    resolved or dropped more than 30 days ago are pruned."""
    by_id = {w["id"]: dict(w) for w in old}
    for w in new:
        prev = by_id.get(w["id"])
        item = dict(w)
        if prev:
            item["first_seen"] = prev.get("first_seen", item["first_seen"])
            if item["status"] != prev.get("status"):
                item["status_since"] = str(today)
            else:
                item["status_since"] = prev.get("status_since", prev.get("first_seen"))
        else:
            item["status_since"] = str(today)
        item["last_update"] = str(today)
        by_id[w["id"]] = item
    out = []
    for w in by_id.values():
        if w.get("status") in ("resolved", "dropped"):
            since = dt.date.fromisoformat(str(w.get("status_since") or today)[:10])
            if (today - since).days > 30:
                continue
        out.append(w)
    return sorted(out, key=lambda w: (HORIZONS.index(w.get("horizon", "monthly")), w["id"]))


def discord_summary(brief: dict, meta: dict, changes: dict) -> str:
    m = brief["market"]
    E = max(0.0, min(1.0, 0.5 + 0.5 * m["risk_score"] * m["confidence"]))
    head = (f"🗞️ **{brief['kind'].title()} brief · {brief['date']}**\n"
            f"Risk tone {m['risk_score']:+.2f} (confidence {m['confidence']:.2f})"
            + (f" → **STAND DOWN**: {m['stand_down_reason']}" if m["stand_down"]
               else f" → about {E:.0%} invested"))
    lines = [head, m["summary"]]
    top = sorted(brief["stocks"], key=lambda s: -s["score"] * s["confidence"])[:6]
    if top:
        lines.append("Stocks: " + ", ".join(f"{s['ticker']} {s['score']:+.1f}" for s in top))
    secs = sorted(brief["sectors"].items(), key=lambda kv: -kv[1]["score"])
    if secs:
        lines.append("Sectors: " + ", ".join(f"{k} {v['score']:+.1f}" for k, v in secs[:3]) + " … "
                     + ", ".join(f"{k} {v['score']:+.1f}" for k, v in secs[-2:]))
    for label, key in (("New on watch", "new"), ("Escalating", "escalating"), ("Resolved", "resolved")):
        if changes.get(key):
            lines.append(f"{label}: " + "; ".join(changes[key][:5]))
    mv = brief.get("movers") or []
    if mv:
        rev = [m["ticker"] for m in mv if m["move"] < 0 and not m["fundamental"]]
        dri = [m["ticker"] for m in mv if m["move"] > 0 and m["fundamental"] and m["expected"] == "drift"]
        lines.append(f"Movers: {len(mv)} classified · rebound buys: {', '.join(rev) or 'none'} · "
                     f"drift buys: {', '.join(dri) or 'none'}")
    hi = [e for e in brief["events"] if e["importance"] == "high"][:4]
    if hi:
        lines.append("Key events: " + "; ".join(f"{e['when']} {e['what']}" for e in hi))
    lines.append(f"_{meta.get('web_searches') or 0} searches, {meta.get('duration_s')}s · full report: "
                 f"data/research/reports/{brief['date']}_{brief['kind']}.md_")
    return "\n".join(lines)


def _notifier():
    """Jordan, with the same webhook and dedupe state as the trader's default account settings."""
    from trading.deploy.main import load_secrets
    from trading.deploy.notify import Notifier
    load_secrets()
    return Notifier(os.environ.get("TRADING_ALERT_WEBHOOK"),
                    state_file=Path("trading/state/notify_state.json"))


def run_research(kind: str, now: dt.datetime | None = None, model: str = DEFAULT_MODEL,
                 account: str | None = "news_regime_sim", notify: bool = True,
                 caller=call_claude, movers_fn=compute_movers) -> dict:
    now = now or _now_et()
    old_watch = load_watchlist()
    recent = load_briefs()
    movers = []
    try:
        movers = movers_fn(kind, now) if movers_fn else []
    except Exception as e:                           # no movers list never blocks the brief
        log.error("movers list failed: %s", e)
    prompt = build_prompt(kind, now, old_watch, recent, _holdings(account), movers)
    raw, meta = caller(prompt, model=model)
    brief = normalise(raw, date=str(now.date()), kind=kind,
                      generated_at=_now_et().isoformat(timespec="seconds") if caller is call_claude
                      else now.isoformat(timespec="seconds"), model=model, movers_input=movers)
    brief["run"] = {**meta, "prompt_version": PROMPT_VERSION}
    report = str(raw.get("report_markdown") or "")
    save_brief(brief, report_md=report)
    watch = merge_watchlist(old_watch, brief["watchlist"], now.date())
    save_watchlist(watch)
    old_status = {w["id"]: w.get("status") for w in old_watch}
    changes = {k: [w["theme"] for w in brief["watchlist"]
                   if w["status"] == k and old_status.get(w["id"]) != k] for k in ("new", "escalating", "resolved")}
    if notify:
        try:
            _notifier().send(discord_summary(brief, meta, changes))
        except Exception as e:                       # a notification never fails the research run
            log.error("brief notification failed: %s", e)
    return brief


@click.group()
def cli():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@cli.command()
@click.option("--kind", type=click.Choice(["auto", "morning", "midday"]), default="auto")
@click.option("--force", is_flag=True, help="Run even outside the time window or if today's brief exists.")
@click.option("--model", default=DEFAULT_MODEL, show_default=True)
@click.option("--no-notify", is_flag=True)
def run(kind, force, model, no_notify):
    """Write today's brief if one is due (or the one named, with --force)."""
    now = _now_et()
    if kind == "auto":
        kind = due_kind(now)
        if kind is None:
            return
    elif not force and (brief_path(str(now.date()), kind).exists() or not _is_session(now.date())):
        click.echo(f"{kind} brief for {now.date()} exists or not a trading day (use --force)")
        return
    log.info("research %s brief starting (%s)", kind, model)
    try:
        b = run_research(kind, now, model=model, notify=not no_notify)
    except Exception as e:
        log.exception("research run failed")
        try:
            _notifier().alert(
                f"[research] {kind} brief failed: {type(e).__name__}: {str(e)[:300]}", now.date())
        except Exception:
            pass
        raise SystemExit(1)
    m = b["market"]
    log.info("brief saved: risk %+.2f conf %.2f stand_down=%s, %d stocks, %d watch items",
             m["risk_score"], m["confidence"], m["stand_down"], len(b["stocks"]), len(b["watchlist"]))


@cli.command()
def show():
    """Print the latest brief's headline numbers and the watchlist."""
    briefs = load_briefs()
    if not briefs:
        click.echo("no briefs yet")
        return
    b = briefs[-1]
    click.echo(json.dumps({k: b[k] for k in ("generated_at", "kind", "market", "sectors", "stocks")}, indent=1))
    for w in load_watchlist():
        click.echo(f"[{w['horizon']:7s}] {w['status']:10s} {w['id']}: {w['theme']}")


if __name__ == "__main__":
    cli()
