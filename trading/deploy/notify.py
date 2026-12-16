"""Slack / Discord notifications for the trading pipeline.

One incoming-webhook URL in ``TRADING_ALERT_WEBHOOK`` (``trading/deploy/.secrets.env``):

* ``https://hooks.slack.com/services/...``          -> Slack
* ``https://discord.com/api/webhooks/...``          -> Discord

Two kinds of message:

* **alerts**: something needs a human (an aborted pre-close, rejected orders, a
  risk action). Each distinct alert is sent at most once per day, because the
  scheduler re-runs every few minutes and a stuck condition would otherwise
  ping every run.
* **digests**: one message per run that did something, with the orders sent
  before the close and each account's equity and day P&L after it.

Sending never raises: a failed notification must not stop the trader.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger("trading")

DISCORD_LIMIT = 1900          # Discord rejects content over 2000 characters
SLACK_LIMIT = 3500


def webhook_kind(url: str | None) -> str | None:
    if not url:
        return None
    if "hooks.slack.com" in url:
        return "slack"
    if "discord.com/api/webhooks" in url or "discordapp.com/api/webhooks" in url:
        return "discord"
    return "generic"


def chunks(text: str, limit: int) -> list[str]:
    """Split on line breaks so each piece fits the platform's limit."""
    out, cur = [], ""
    for line in text.splitlines():
        while len(line) > limit:                       # one huge line: hard split
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:limit])
            line = line[limit:]
        if cur and len(cur) + 1 + len(line) > limit:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out or [""]


def _default_post(url: str, payload: dict):
    import requests
    return requests.post(url, json=payload, timeout=10)


class Notifier:
    def __init__(self, url: str | None, state_file: Path | str | None = None,
                 post: Callable[[str, dict], object] | None = None,
                 username: str = "Jordan"):
        self.url = url
        self.kind = webhook_kind(url)
        self.state_file = Path(state_file) if state_file else None
        self.post = post or _default_post
        self.username = username

    @property
    def enabled(self) -> bool:
        return self.kind is not None

    # ── transport ────────────────────────────────────────────────────────
    def _payload(self, text: str) -> dict:
        if self.kind == "slack":
            return {"text": text}
        if self.kind == "discord":
            return {"content": text, "username": self.username,
                    "allowed_mentions": {"parse": []}}          # never @everyone from data
        return {"text": text, "content": text}

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        limit = DISCORD_LIMIT if self.kind == "discord" else SLACK_LIMIT
        ok = True
        for part in chunks(text, limit):
            for attempt in range(2):
                try:
                    r = self.post(self.url, self._payload(part))
                    code = getattr(r, "status_code", 200)
                    if code == 429 and attempt == 0:           # rate limited: wait once
                        wait = 1.0
                        try:
                            wait = float(r.json().get("retry_after", 1.0))
                        except Exception:
                            pass
                        time.sleep(min(wait, 5.0))
                        continue
                    if code >= 400:
                        log.error("notification rejected (%s): %s", code, getattr(r, "text", "")[:200])
                        ok = False
                    break
                except Exception as e:
                    log.error("notification failed: %s", e)
                    ok = False
                    break
        return ok

    # ── per-day memory (dedupe, last equity) ─────────────────────────────
    def _load(self) -> dict:
        if self.state_file and self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text())
            except Exception:
                return {}
        return {}

    def _store(self, state: dict) -> None:
        if not self.state_file:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(self.state_file)

    def alert(self, msg: str, today: dt.date | None = None) -> bool:
        """Send an alert unless the same text was already sent today."""
        log.warning("ALERT: %s", msg)
        if not self.enabled:
            return False
        day = str(today or dt.date.today())
        key = hashlib.sha1(msg.encode()).hexdigest()[:16]
        st = self._load()
        sent = st.get("alerts", {})
        if sent.get("day") != day:
            sent = {"day": day, "keys": []}
        if key in sent["keys"]:
            return False
        ok = self.send(f"🚨 {msg}")
        if ok:
            sent["keys"].append(key)
            st["alerts"] = sent
            self._store(st)
        return ok

    def get(self, key: str, default=None):
        return self._load().get(key, default)

    def set(self, key: str, value) -> None:
        st = self._load()
        st[key] = value
        self._store(st)

    def last_equity(self, account: str) -> float | None:
        return self._load().get("equity", {}).get(account)

    def remember_equity(self, account: str, equity: float) -> None:
        st = self._load()
        st.setdefault("equity", {})[account] = equity
        self._store(st)


# ── message formatting ────────────────────────────────────────────────────
def _money(x: float) -> str:
    return f"${x:,.0f}"


def format_pre_close(account: str, res: dict) -> str | None:
    status = res.get("status")
    if status not in ("submitted", "dry_run"):
        return None
    orders = res.get("orders") or []
    auction = "MOO" if res.get("phase") == "pre-open" else "MOC"
    mode = "LIVE MONEY" if res.get("live_money") else ("dry run" if status == "dry_run" else "paper")
    buys = [o for o in orders if o["side"] == "buy"]
    sells = [o for o in orders if o["side"] == "sell"]
    gross = sum(abs(o["notional"]) for o in orders)
    head = f"**{account}** ({mode}): "
    if not orders:
        head += "no orders, holdings already on target"
    else:
        head += (f"{len(orders)} {auction} orders, {len(buys)} buy / {len(sells)} sell, "
                 f"{_money(gross)} traded on a {_money(res.get('capital', 0))} sleeve")
    lines = [head]
    if res.get("retired"):
        lines.append(f"  🪦 retired: liquidating ({res['retired'].get('reason', '')})")
    if res.get("rebalance"):
        lines.append("  rebalance day")
    rejected = [r for r in res.get("results") or [] if r.get("error")]
    if rejected:
        lines.append(f"  ⚠️ {len(rejected)} rejected")
    target = res.get("target") or {}
    if target:
        top = sorted(target.items(), key=lambda kv: -abs(kv[1]))[:8]
        lines.append("  target: " + ", ".join(f"{s} {w:.0%}" for s, w in top)
                     + (f" (+{len(target) - 8} more)" if len(target) > 8 else ""))
    else:
        lines.append("  target: all cash")
    return "\n".join(lines)


def format_post_close(account: str, res: dict, prev_equity: float | None,
                      since_start: str | None = None) -> str | None:
    if res.get("status") != "done":
        return None
    eq = float(res.get("equity", 0.0))
    line = f"**{account}**: equity {_money(eq)}"
    if prev_equity:
        chg = eq - prev_equity
        line += f", day {'+' if chg >= 0 else '−'}{_money(abs(chg))} ({chg / prev_equity:+.2%})"
    if since_start:
        line += f"; {since_start}"
    act = res.get("risk_action") or {}
    if res.get("retired"):
        r = res["retired"]
        line += f"\n  🪦 RETIRED ({r.get('date')}): {r.get('reason')}"
    elif act.get("liquidate"):
        line += "\n  🛑 risk overlay: liquidate at the next close"
    elif act.get("exit"):
        line += f"\n  ✂️ stop exits next session: {', '.join(act['exit'][:10])}"
    return line


def digest(phase: str, lines: list[str], today: dt.date | None = None) -> str | None:
    lines = [ln for ln in lines if ln]
    if not lines:
        return None
    title = {"pre-open": "🔔 Orders for today's open",
             "pre-close": "📤 Orders for today's close",
             "post-close": "📊 After the close"}.get(phase, f"Trading run ({phase})")
    return f"{title} · {today or dt.date.today()}\n" + "\n".join(lines)
