"""Is it making money? Per-account equity history, metrics and a scoreboard.

Each account keeps ``trading/state/<account>/equity.csv`` (one row per
post-close: date, equity, capital, spy_close), written by the deploy loop.
Older accounts without that file are reconstructed from the ``post_close``
events of their journal.

Returns are measured on the strategy sleeve (``capital``): deposits and
withdrawals go to the reserve, so they never show up as gains or losses.
SPY is "bought" at the account's first recorded close, so the comparison
covers exactly the same days.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

COLUMNS = ["date", "equity", "capital", "spy_close"]
MIN_DAYS_FOR_SHARPE = 20
NOISY_BELOW = 126


def equity_path(state_dir: str | Path, account: str) -> Path:
    return Path(state_dir) / account / "equity.csv"


def record_equity(state_dir: str | Path, account: str, date: str, equity: float, capital: float,
                  spy_close: float | None) -> Path:
    """Upsert today's row (a re-run of the same day replaces it)."""
    p = equity_path(state_dir, account)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = _read_csv(p)
    row = {"date": str(date), "equity": float(equity), "capital": float(capital),
           "spy_close": float(spy_close) if spy_close is not None and math.isfinite(spy_close) else math.nan}
    df = df[df["date"] != str(date)]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("date")
    tmp = p.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(p)
    return p


def _read_csv(p: Path) -> pd.DataFrame:
    if p.exists():
        try:
            df = pd.read_csv(p, dtype={"date": str})
            return df[COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=COLUMNS)


def _from_journal(state_dir: str | Path, account: str) -> pd.DataFrame:
    rows = {}
    j = Path(state_dir) / account / "journal.jsonl"
    if not j.exists():
        return pd.DataFrame(columns=COLUMNS)
    for line in j.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") != "post_close":
            continue
        date = str(r.get("date") or r.get("ts", "")[:10])
        rows[date] = {"date": date, "equity": r.get("equity"), "capital": r.get("capital"),
                      "spy_close": r.get("spy_close", math.nan)}
    return pd.DataFrame(sorted(rows.values(), key=lambda x: x["date"]), columns=COLUMNS)


def load_equity(state_dir: str | Path, account: str) -> pd.DataFrame:
    df = _read_csv(equity_path(state_dir, account))
    if df.empty:
        df = _from_journal(state_dir, account)
    if df.empty:
        return df
    df = df.dropna(subset=["capital"]).copy()
    df["capital"] = df["capital"].astype(float)
    df["spy_close"] = pd.to_numeric(df["spy_close"], errors="coerce")
    return df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def _retired(state_dir: str | Path, account: str):
    try:
        return json.loads((Path(state_dir) / account / "state.json").read_text()).get("retired")
    except Exception:
        return None


def metrics(df: pd.DataFrame) -> dict:
    """Since-start statistics of one account's sleeve (and SPY over the same days)."""
    out = {"days": 0, "start": None, "end": None, "capital": None, "total_return": None,
           "spy_return": None, "excess": None, "vol": None, "sharpe": None, "noisy": True,
           "max_drawdown": None, "best_day": None, "worst_day": None}
    if df is None or df.empty:
        return out
    cap = df["capital"].astype(float).reset_index(drop=True)
    out.update(days=len(cap), start=df["date"].iloc[0], end=df["date"].iloc[-1], capital=float(cap.iloc[-1]))
    out["total_return"] = float(cap.iloc[-1] / cap.iloc[0] - 1) if cap.iloc[0] > 0 else None
    spy = df["spy_close"].astype(float).reset_index(drop=True)
    if spy.notna().iloc[0] and spy.notna().iloc[-1]:
        out["spy_return"] = float(spy.iloc[-1] / spy.iloc[0] - 1)
        if out["total_return"] is not None:
            out["excess"] = out["total_return"] - out["spy_return"]
    rets = cap.pct_change().dropna()
    if len(rets):
        out["best_day"] = float(rets.max())
        out["worst_day"] = float(rets.min())
    if len(rets) >= 2:
        sd = float(rets.std())
        out["vol"] = sd * math.sqrt(252)
        if len(rets) >= MIN_DAYS_FOR_SHARPE and sd > 0:
            out["sharpe"] = float(rets.mean() / sd * math.sqrt(252))
    out["noisy"] = len(rets) < NOISY_BELOW
    out["max_drawdown"] = float((cap / cap.cummax() - 1).min())
    return out


def scoreboard(state_dir: str | Path, accounts: list[str]) -> list[dict]:
    rows = []
    for a in accounts:
        m = metrics(load_equity(state_dir, a))
        m["account"] = a
        m["retired"] = _retired(state_dir, a)
        rows.append(m)
    return rows


def _pct(x, digits=1) -> str:
    return "–" if x is None else f"{x:+.{digits}%}"


def since_start_text(m: dict) -> str | None:
    if not m or m.get("total_return") is None or m["days"] < 2:
        return None
    s = f"since start: {_pct(m['total_return'])}"
    if m.get("spy_return") is not None:
        s += f" (SPY {_pct(m['spy_return'])})"
    return s


def format_table(rows: list[dict]) -> str:
    head = f"{'account':28s} {'days':>4s} {'return':>8s} {'SPY':>8s} {'vs SPY':>8s} {'max DD':>7s} " \
           f"{'vol':>6s} {'Sharpe':>8s} {'best':>7s} {'worst':>7s}"
    lines = [head, "-" * len(head)]
    for r in rows:
        sharpe = "–" if r["sharpe"] is None else f"{r['sharpe']:.2f}{'*' if r['noisy'] else ''}"
        vol = "–" if r["vol"] is None else f"{r['vol']:.0%}"
        lines.append(f"{r['account'][:28]:28s} {r['days']:>4d} {_pct(r['total_return']):>8s} "
                     f"{_pct(r['spy_return']):>8s} {_pct(r['excess']):>8s} {_pct(r['max_drawdown']):>7s} "
                     f"{vol:>6s} {sharpe:>8s} {_pct(r['best_day']):>7s} {_pct(r['worst_day']):>7s}"
                     + ("  RETIRED" if r.get("retired") else ""))
    lines.append(f"* Sharpe from fewer than {NOISY_BELOW} days is mostly noise; shown from "
                 f"{MIN_DAYS_FOR_SHARPE} days.")
    return "\n".join(lines)


def format_discord(rows: list[dict], today: dt.date | None = None) -> str:
    live = [r for r in rows if r["days"] >= 2 and r["total_return"] is not None]
    head = f"🏁 **Weekly scoreboard · {today or dt.date.today()}**"
    if not live:
        return head + "\nNo account has two closes yet."
    lines = [head]
    for r in sorted(live, key=lambda r: -(r["total_return"] or 0)):
        sharpe = "" if r["sharpe"] is None else f", Sharpe {r['sharpe']:.2f}{' (noisy)' if r['noisy'] else ''}"
        lines.append(f"**{r['account']}**: {_pct(r['total_return'])} vs SPY {_pct(r['spy_return'])} "
                     f"over {r['days']} days, max DD {_pct(r['max_drawdown'])}{sharpe}"
                     + (" 🪦 retired" if r.get("retired") else ""))
    winners = sum(1 for r in live if (r["total_return"] or 0) > 0)
    lines.append(f"_{winners} of {len(live)} accounts are up since they started._")
    return "\n".join(lines)


def weekly_post_due(now: dt.datetime, last_posted_week: str | None) -> bool:
    """Fridays from 16:40 ET (after the post-close), once per ISO week."""
    if now.weekday() != 4 or now.time() < dt.time(16, 40):
        return False
    week = f"{now.isocalendar()[0]}-W{now.isocalendar()[1]:02d}"
    return last_posted_week != week


def week_key(now: dt.datetime) -> str:
    return f"{now.isocalendar()[0]}-W{now.isocalendar()[1]:02d}"
