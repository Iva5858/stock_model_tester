"""Go-live gate: real money only after a clean paper record.

Called before a broker is built with ``broker.mode: live`` (the environment
confirmation ``TRADING_LIVE_CONFIRM`` is checked separately by the broker).
The account named in ``go_live.paper_record_account`` must have:

* at least ``min_paper_sessions`` post-close records;
* no position-mismatch or run-failure alert in its last 10 sessions;
* not be retired;
* a sleeve drawdown no deeper than ``max_paper_drawdown``.

Any failure raises ``PermissionError`` with every reason, so nothing live is built.
"""
from __future__ import annotations

import json
from pathlib import Path

from trading.deploy.scoreboard import load_equity, metrics

BAD_ALERTS = ("mismatch", "run failed")


def go_live_problems(cfg) -> list[str]:
    g = cfg.go_live
    if not g.paper_record_account:
        return ["set go_live.paper_record_account to the paper account whose record qualifies this one"]
    acct = g.paper_record_account
    base = Path(cfg.state_dir) / acct
    problems = []
    eq = load_equity(cfg.state_dir, acct)
    if len(eq) < g.min_paper_sessions:
        problems.append(f"{acct} has {len(eq)} paper sessions; need {g.min_paper_sessions}")
    m = metrics(eq)
    if m["max_drawdown"] is not None and -m["max_drawdown"] > g.max_paper_drawdown:
        problems.append(f"{acct} paper drawdown {m['max_drawdown']:.1%} is deeper than "
                        f"-{g.max_paper_drawdown:.0%}")
    try:
        st = json.loads((base / "state.json").read_text())
    except Exception:
        st = {}
    if st.get("retired"):
        problems.append(f"{acct} is retired ({st['retired'].get('reason')})")
    recent = set(eq["date"].tail(10)) if len(eq) else set()
    bad = []
    for name in ("alerts.jsonl", "journal.jsonl"):
        p = base / name
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            day = str(r.get("date") or r.get("ts", ""))[:10]
            text = (str(r.get("msg", "")) + " " + str(r.get("reason", ""))).lower()
            if day in recent and any(b in text for b in BAD_ALERTS):
                bad.append(f"{day}: {text.strip()[:80]}")
    if bad:
        problems.append(f"{acct} had {len(bad)} mismatch / run-failure events in its last 10 sessions "
                        f"(e.g. {bad[0]})")
    return problems


def check_go_live(cfg) -> None:
    """Raise PermissionError unless this live account may trade real money."""
    if cfg.broker.mode != "live":
        return
    problems = go_live_problems(cfg)
    if problems:
        raise PermissionError("go-live gate: live trading refused: " + "; ".join(problems))
