"""Missed-run watchdog and first-week health review.

``check`` runs at the end of every scheduler tick (``run --phase auto``) and
returns alerts for anything that was due and did not happen:

* a trade phase (pre-open / pre-close / post-close) not done by its deadline;
* a research brief missing (only when an account trades on briefs);
* a gap in the scheduler's heartbeat during trading hours (the Mac slept or
  the launchd job stopped).

``health_report`` summarises the last few sessions of every account for the
human review after the first days of trading.

Times are naive US/Eastern. Early closes are treated as 16:00 (as in
``trading.live.calendar``). Nothing here may raise into the trading run.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

OPEN, CLOSE = dt.time(9, 30), dt.time(16, 0)
DEADLINES = {                      # phase -> (state key, deadline as minutes after the open/close)
    "pre_open": ("last_pre_open", OPEN, 5),
    "pre_close": ("last_pre_close", CLOSE, -5),
    "post_close": ("last_post_close", CLOSE, 60),
}
BRIEF_DEADLINES = {"morning": dt.time(9, 5), "midday": dt.time(14, 55)}
AWAKE_WINDOW = (dt.time(5, 30), dt.time(17, 0))
MAX_GAP = dt.timedelta(minutes=20)
NEWS_STRATEGIES = {"news_regime", "news_movers"}
#: skips that are aborts needing a look (the others are normal: "too early", "already ran today", ...)
ABORT_SKIPS = ("order check failed", "stale data", "too late", "did not cancel", "blocked", "mismatch")


def _at(day: dt.date, t: dt.time, plus_min: int = 0) -> dt.datetime:
    return dt.datetime.combine(day, t) + dt.timedelta(minutes=plus_min)


def _state(cfg) -> dict:
    try:
        return json.loads((Path(cfg.state_dir) / cfg.account_name / "state.json").read_text())
    except Exception:
        return {}


def inception(cfg) -> dt.datetime | None:
    """When the account first ran (first journal entry); None if it never has.
    Deadlines before this moment are not "missed": the account did not exist yet."""
    try:
        with (Path(cfg.state_dir) / cfg.account_name / "journal.jsonl").open() as f:
            return dt.datetime.fromisoformat(json.loads(f.readline())["ts"])
    except Exception:
        return None


def uses_briefs(cfgs) -> bool:
    return any(c.strategy.name in NEWS_STRATEGIES for c in cfgs)


def check(now: dt.datetime, cfgs: list, is_session, briefs_dir: Path = Path("data/research/briefs"),
          heartbeat: Path = Path("trading/state/heartbeat")) -> list[str]:
    """Alerts due at ``now``; also records this tick's heartbeat."""
    alerts: list[str] = []
    today = now.date()
    session = is_session(today)

    prev = None
    try:
        prev = dt.datetime.fromisoformat(heartbeat.read_text().strip())
    except Exception:
        pass
    if prev is not None and session and now - prev > MAX_GAP:
        lo, hi = _at(today, AWAKE_WINDOW[0]), _at(today, AWAKE_WINDOW[1])
        overlap = min(now, hi) - max(prev, lo)
        if overlap > MAX_GAP:
            alerts.append(f"[watchdog] no scheduler run between {max(prev, lo):%H:%M} and {min(now, hi):%H:%M} ET: "
                          "the Mac was asleep or the job stopped. Check that runs were not missed.")
    try:
        heartbeat.parent.mkdir(parents=True, exist_ok=True)
        heartbeat.write_text(now.isoformat(timespec="seconds"))
    except Exception:
        pass

    if not session:
        return alerts
    for cfg in cfgs:
        st = _state(cfg)
        if st.get("retired") or Path(cfg.checks.kill_switch_file).exists():
            continue
        born = inception(cfg)
        if born is None:                       # never ran: failures surface as "run failed" alerts
            continue
        for phase in cfg.schedule.phases:
            key, anchor, plus = DEADLINES[phase]
            due = _at(today, anchor, plus)
            if due < born:
                continue
            if now >= due and st.get(key) != str(today):
                alerts.append(f"[{cfg.account_name}] {phase.replace('_', '-')} did not run today "
                              f"(due by {_at(today, anchor, plus):%H:%M} ET)")
    news_born = [b for b in (inception(c) for c in cfgs if c.strategy.name in NEWS_STRATEGIES) if b]
    if uses_briefs(cfgs) and news_born:
        started = min(news_born)
        for kind, deadline in BRIEF_DEADLINES.items():
            if _at(today, deadline) < started:
                continue
            if now.time() >= deadline and not (briefs_dir / f"{today}_{kind}.json").exists():
                alerts.append(f"[research] {kind} brief missing for {today} (due by {deadline:%H:%M} ET); "
                              "the news account trades on the previous brief or goes to cash")
    return alerts


# ── first-week review ─────────────────────────────────────────────────────
def _journal(cfg) -> list[dict]:
    p = Path(cfg.state_dir) / cfg.account_name / "journal.jsonl"
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _alerts_log(cfg) -> list[dict]:
    p = Path(cfg.state_dir) / cfg.account_name / "alerts.jsonl"
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def recent_sessions(today: dt.date, n: int, is_session) -> list[dt.date]:
    days, d = [], today
    while len(days) < n:
        if is_session(d):
            days.append(d)
        d -= dt.timedelta(days=1)
    return sorted(days)


def day_summary(cfg, day: dt.date, journal: list[dict], alerts: list[dict], log_lines: list[str],
                now: dt.datetime) -> dict:
    ds = str(day)
    ev = [r for r in journal if str(r.get("ts", ""))[:10] == ds or r.get("date") == ds]
    names = [r.get("event", "") for r in ev]
    ran = {}
    for ph in cfg.schedule.phases:
        if ph == "post_close":
            ran[ph] = "post_close" in names
        else:
            ran[ph] = any(n.startswith(ph + "_") and not n.endswith(("_skipped", "_dry_run", "_submitting"))
                          for n in names)
    submitted = [r for r in ev if r.get("event", "").endswith("_submitted")]
    n_orders = sum(len(r.get("results") or []) for r in submitted)
    rejected = sum(1 for r in submitted for x in (r.get("results") or []) if x.get("error"))
    rejected += sum(len(r.get("symbols") or []) for r in ev if r.get("event") == "sim_orders_rejected")
    skips = [r.get("reason", "") for r in ev if r.get("event", "").endswith("_skipped")]
    recon = [r.get("event") for r in ev if r.get("event") in ("split_reconciled", "open_fill_reconciled")]
    mismatch = [s for s in skips if "mismatch" in s]
    aborts = [s for s in skips if any(a in s for a in ABORT_SKIPS)]
    day_alerts = [a.get("msg", "") for a in alerts if str(a.get("ts", ""))[:10] == ds]
    errors = [ln for ln in log_lines if ln.startswith(ds) and f"[{cfg.account_name}]" in ln
              and ("run failed" in ln or "Traceback" in ln or "ERROR" in ln)]
    retired = [r for r in ev if r.get("event") == "retired"]

    missing = []
    for ph, done in ran.items():
        key, anchor, plus = DEADLINES[ph]
        if not done and now >= _at(day, anchor, plus):
            missing.append(ph)
    attention = bool(missing or rejected or mismatch or aborts or errors or retired)
    return {"day": ds, "ran": ran, "orders": n_orders, "rejected": rejected, "skips": skips, "aborts": aborts,
            "reconciled": recon, "mismatch": mismatch, "alerts": day_alerts, "errors": len(errors),
            "retired": bool(retired), "missing": missing, "attention": attention}


def health_report(cfgs: list, now: dt.datetime, days: int, is_session,
                  briefs_dir: Path = Path("data/research/briefs")) -> tuple[str, bool]:
    """Text report and whether everything passed."""
    sessions = recent_sessions(now.date(), days, is_session)
    lines, all_ok = [], True
    log_cache: dict[str, list[str]] = {}
    for cfg in cfgs:
        lp = Path(cfg.state_dir) / "trader.log"
        if str(lp) not in log_cache:
            log_cache[str(lp)] = lp.read_text(errors="replace").splitlines() if lp.exists() else []
        journal, alerts = _journal(cfg), _alerts_log(cfg)
        lines.append(f"\n== {cfg.account_name} ({cfg.strategy.name}, {cfg.broker.name}/{cfg.broker.mode})")
        acct_ok = True
        started = min((str(r.get("ts", ""))[:10] for r in journal if r.get("ts")), default=None)
        for d in sessions:
            if started is None or str(d) < started:
                lines.append(f"  {d}  not started")
                continue
            s = day_summary(cfg, d, journal, alerts, log_cache[str(lp)], now)
            phases = " ".join(f"{p.replace('_', '-')}:{'ok' if v else ('MISSING' if p in s['missing'] else '-')}"
                              for p, v in s["ran"].items())
            extra = []
            if s["orders"]:
                extra.append(f"{s['orders']} orders")
            if s["rejected"]:
                extra.append(f"{s['rejected']} REJECTED")
            if s["reconciled"]:
                extra.append("reconciled: " + ",".join(sorted(set(s["reconciled"]))))
            if s["mismatch"]:
                extra.append("POSITION MISMATCH")
            if s["errors"]:
                extra.append(f"{s['errors']} errors in trader.log")
            if s["retired"]:
                extra.append("RETIRED")
            if s["aborts"]:
                extra.append("ABORTED: " + "; ".join(sorted(set(x[:60] for x in s["aborts"]))))
            elif s["skips"]:
                extra.append("skips: " + "; ".join(sorted(set(x[:60] for x in s["skips"])))[:160])
            if s["alerts"]:
                extra.append(f"{len(s['alerts'])} alerts")
            flag = "ATTENTION" if s["attention"] else "ok"
            lines.append(f"  {s['day']}  {phases}  {', '.join(extra)}  [{flag}]")
            acct_ok &= not s["attention"]
        lines.append(f"  verdict: {'PASS' if acct_ok else 'ATTENTION'}")
        all_ok &= acct_ok
    if uses_briefs(cfgs):
        lines.append("\n== research briefs")
        first = min((p.name[:10] for p in briefs_dir.glob("*.json")), default=None) if briefs_dir.exists() else None
        for d in sessions:
            if first is None or str(d) < first:
                lines.append(f"  {d}  not started")
                continue
            have = [k for k in BRIEF_DEADLINES if (briefs_dir / f"{d}_{k}.json").exists()]
            due = [k for k, t in BRIEF_DEADLINES.items() if now >= _at(d, t)]
            miss = [k for k in due if k not in have]
            all_ok &= not miss
            lines.append(f"  {d}  {', '.join(have) or 'none'}" + (f"  MISSING: {', '.join(miss)}" if miss else ""))
    lines.append(f"\nOVERALL: {'PASS' if all_ok else 'ATTENTION'}")
    return "\n".join(lines), all_ok
