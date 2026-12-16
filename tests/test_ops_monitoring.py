"""Operations: scoreboard, missed-run watchdog, health review, go-live gate, wiring."""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading.core.config import TradingConfig  # noqa: E402
from trading.deploy import scoreboard as sb  # noqa: E402
from trading.deploy import watchdog as wd  # noqa: E402
from trading.deploy.golive import check_go_live, go_live_problems  # noqa: E402

WED = dt.date(2026, 12, 16)


def weekdays(d):
    return d.weekday() < 5


def cfg(tmp, name="acct", strategy="corr_timing", phases=("pre_close", "post_close"), **extra):
    d = {"account_name": name, "state_dir": str(tmp / "state"),
         "broker": {"name": "sim", "sim_state_file": str(tmp / f"{name}.json")},
         "strategy": {"name": strategy},
         "checks": {"kill_switch_file": str(tmp / "KILL")},
         "schedule": {"phases": list(phases)}}
    d.update(extra)
    c = TradingConfig.from_dict(d)
    c.validate()
    return c


def write_state(c, **state):
    d = Path(c.state_dir) / c.account_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state))
    if not (d / "journal.jsonl").exists():            # the account has been running for a while
        journal(c, {"ts": "2026-12-01T09:00:00", "event": "cash_flow"})


def journal(c, *recs):
    d = Path(c.state_dir) / c.account_name
    d.mkdir(parents=True, exist_ok=True)
    with (d / "journal.jsonl").open("a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def equity_rows(tmp, name, caps, spys=None, start=WED):
    days = [d for d in pd.bdate_range(start, periods=len(caps))]
    for i, (d, c) in enumerate(zip(days, caps)):
        sb.record_equity(tmp / "state", name, str(d.date()), c + 1000, c, (spys or [None] * len(caps))[i])


# ── scoreboard ──────────────────────────────────────────────────────────────
def test_record_equity_upserts_and_metrics(tmp_path):
    equity_rows(tmp_path, "a", [100, 110, 99, 121], [10, 10.5, 10, 11])
    sb.record_equity(tmp_path / "state", "a", str(WED), 1100, 100, 10)       # re-run of day 1 replaces it
    df = sb.load_equity(tmp_path / "state", "a")
    assert len(df) == 4
    m = sb.metrics(df)
    assert m["total_return"] == pytest.approx(0.21) and m["spy_return"] == pytest.approx(0.10)
    assert m["excess"] == pytest.approx(0.11)
    assert m["max_drawdown"] == pytest.approx(99 / 110 - 1)
    assert m["best_day"] == pytest.approx(121 / 99 - 1) and m["worst_day"] == pytest.approx(99 / 110 - 1)
    assert m["sharpe"] is None and m["noisy"]                               # fewer than 20 days
    text = sb.format_table(sb.scoreboard(tmp_path / "state", ["a", "missing"]))
    assert "+21.0%" in text and "missing" in text
    assert sb.since_start_text(m) == "since start: +21.0% (SPY +10.0%)"


def test_sharpe_after_twenty_days_and_noisy_flag(tmp_path):
    caps = [100 * (1.001 ** i) * (1 + 0.002 * (-1) ** i) for i in range(30)]
    equity_rows(tmp_path, "a", caps)
    m = sb.metrics(sb.load_equity(tmp_path / "state", "a"))
    assert m["sharpe"] is not None and m["noisy"] and m["spy_return"] is None


def test_equity_reconstructed_from_journal(tmp_path):
    c = cfg(tmp_path)
    journal(c, {"ts": "2026-12-16T16:30:00", "event": "post_close", "equity": 50000, "capital": 50000},
            {"ts": "2026-12-17T16:30:00", "event": "pre_close_hold"},
            {"ts": "2026-12-17T16:31:00", "event": "post_close", "date": "2026-12-17", "equity": 50500,
             "capital": 50500, "spy_close": 690})
    m = sb.metrics(sb.load_equity(c.state_dir, "acct"))
    assert m["days"] == 2 and m["total_return"] == pytest.approx(0.01)


def test_weekly_post_once_per_friday_week():
    fri = dt.datetime(2026, 12, 18, 16, 45)
    assert sb.weekly_post_due(fri, None)
    assert not sb.weekly_post_due(fri, sb.week_key(fri))
    assert not sb.weekly_post_due(dt.datetime(2026, 12, 18, 16, 0), None)    # before the post-close
    assert not sb.weekly_post_due(dt.datetime(2026, 12, 17, 18, 0), None)    # Thursday


def test_discord_scoreboard_text(tmp_path):
    equity_rows(tmp_path, "up", [100, 103], [10, 10.1])
    equity_rows(tmp_path, "down", [100, 98], [10, 10.1])
    msg = sb.format_discord(sb.scoreboard(tmp_path / "state", ["up", "down", "new"]), WED)
    assert msg.index("**up**") < msg.index("**down**") and "1 of 2 accounts are up" in msg


# ── watchdog ────────────────────────────────────────────────────────────────
def test_watchdog_flags_missed_phases_only_after_deadlines(tmp_path):
    a = cfg(tmp_path, "a", phases=("pre_open", "pre_close", "post_close"))
    write_state(a, last_pre_open=str(WED))
    at = lambda h, m: dt.datetime.combine(WED, dt.time(h, m))                 # noqa: E731

    def chk(t):                                                               # fresh heartbeat: no gap alerts
        hb = tmp_path / f"hb{t:%H%M}"
        return wd.check(t, [a], weekdays, tmp_path, hb)
    assert chk(at(9, 40)) == []                                               # pre-open done
    assert chk(at(15, 50)) == []                                              # pre-close still has time
    out = chk(at(15, 56))
    assert len(out) == 1 and "[a] pre-close did not run" in out[0]
    write_state(a, last_pre_open=str(WED), last_pre_close=str(WED))
    assert chk(at(16, 59)) == []
    assert "post-close did not run" in chk(at(17, 1))[0]
    write_state(a)                                                            # nothing ran
    assert "pre-open did not run" in chk(at(9, 36))[0]


def test_watchdog_skips_retired_killed_and_weekends(tmp_path):
    a, b = cfg(tmp_path, "a"), cfg(tmp_path, "b")
    write_state(a, retired={"date": "x", "reason": "y"})
    write_state(b)
    late = dt.datetime.combine(WED, dt.time(17, 30))
    out = wd.check(late, [a, b], weekdays, tmp_path, tmp_path / "hb")
    assert all("[a]" not in x for x in out) and any("[b]" in x for x in out)
    (tmp_path / "KILL").write_text("")
    assert wd.check(late, [b], weekdays, tmp_path, tmp_path / "hb") == []
    (tmp_path / "KILL").unlink()
    sat = dt.datetime(2026, 12, 19, 17, 30)
    assert wd.check(sat, [b], weekdays, tmp_path, tmp_path / "hb") == []


def test_watchdog_research_briefs_only_with_news_account(tmp_path):
    n = cfg(tmp_path, "n", strategy="news_regime")
    write_state(n, last_pre_close=str(WED), last_post_close=str(WED))
    hb = tmp_path / "hb"
    briefs = tmp_path / "briefs"
    briefs.mkdir()
    t = dt.datetime.combine(WED, dt.time(9, 10))
    assert any("morning brief missing" in x for x in wd.check(t, [n], weekdays, briefs, hb))
    (briefs / f"{WED}_morning.json").write_text("{}")
    assert wd.check(t, [n], weekdays, briefs, hb) == []
    other = cfg(tmp_path, "o")
    write_state(other)
    assert not any("brief" in x for x in wd.check(t, [other], weekdays, tmp_path / "none", hb))


def test_watchdog_heartbeat_gap(tmp_path):
    hb = tmp_path / "hb"
    hb.write_text(dt.datetime.combine(WED, dt.time(6, 0)).isoformat())
    out = wd.check(dt.datetime.combine(WED, dt.time(7, 0)), [], weekdays, tmp_path, hb)
    assert len(out) == 1 and "between 06:00 and 07:00" in out[0]
    assert hb.read_text().startswith(f"{WED}T07:00")                         # heartbeat refreshed
    assert wd.check(dt.datetime.combine(WED, dt.time(7, 10)), [], weekdays, tmp_path, hb) == []
    hb.write_text(dt.datetime.combine(WED, dt.time(1, 0)).isoformat())       # overnight gap: fine
    assert wd.check(dt.datetime.combine(WED, dt.time(5, 40)), [], weekdays, tmp_path, hb) == []


# ── health review ───────────────────────────────────────────────────────────
def test_health_report_pass_and_attention(tmp_path):
    good, bad = cfg(tmp_path, "good"), cfg(tmp_path, "bad")
    journal(good, {"ts": f"{WED}T15:10:00", "event": "pre_close_submitted",
                   "results": [{"symbol": "SPY", "id": "1", "error": None}]},
            {"ts": f"{WED}T16:25:00", "event": "post_close", "equity": 1, "capital": 1})
    journal(bad, {"ts": f"{WED}T15:10:00", "event": "pre_close_skipped",
                  "reason": "position mismatch for B: broker 7, expected 80"},
            {"ts": f"{WED}T15:11:00", "event": "pre_close_dry_run"})
    now = dt.datetime.combine(WED, dt.time(18, 0))
    text, ok = wd.health_report([good, bad], now, 1, weekdays)
    assert not ok
    good_part = text.split("== bad")[0]
    assert "verdict: PASS" in good_part and "1 orders" in good_part
    bad_part = text.split("== bad")[1]
    assert "POSITION MISMATCH" in bad_part and "pre-close:MISSING" in bad_part   # a dry run is not a run
    text, ok = wd.health_report([good], now, 1, weekdays)
    assert ok and "OVERALL: PASS" in text
    text, ok = wd.health_report([good], now, 3, weekdays)                    # days before the account began
    assert ok and text.count("not started") == 2
    journal(good, {"ts": f"{WED}T15:30:00", "event": "pre_close_skipped",
                   "reason": "order check failed: order above max_order_notional"})
    text, ok = wd.health_report([good], now, 1, weekdays)
    assert not ok and "ABORTED: order check failed" in text


def test_health_flags_rejects_and_missing_briefs(tmp_path):
    n = cfg(tmp_path, "n", strategy="news_regime")
    briefs = tmp_path / "briefs"
    briefs.mkdir()
    (briefs / "2026-12-15_midday.json").write_text("{}")                     # briefs began the day before
    journal(n, {"ts": f"{WED}T15:10:00", "event": "pre_close_submitted",
                "results": [{"symbol": "AAA", "id": None, "error": "insufficient buying power"}]},
            {"ts": f"{WED}T16:25:00", "event": "post_close", "equity": 1, "capital": 1})
    text, ok = wd.health_report([n], dt.datetime.combine(WED, dt.time(18, 0)), 1, weekdays,
                                briefs_dir=briefs)
    assert not ok and "1 REJECTED" in text and "MISSING: morning, midday" in text


# ── go-live gate ────────────────────────────────────────────────────────────
def live(tmp, **gl):
    return cfg(tmp, "real", broker={"name": "alpaca", "mode": "live"},
               go_live={"paper_record_account": "paper", **gl})


def test_go_live_refused_without_record_account(tmp_path):
    c = cfg(tmp_path, "real", broker={"name": "alpaca", "mode": "live"})
    with pytest.raises(PermissionError, match="set go_live.paper_record_account"):
        check_go_live(c)
    check_go_live(cfg(tmp_path, "paper_acct"))                                 # paper: never gated


def test_go_live_conditions(tmp_path):
    c = live(tmp_path, min_paper_sessions=5, max_paper_drawdown=0.10)
    equity_rows(tmp_path, "paper", [100, 101, 102])
    assert any("3 paper sessions; need 5" in p for p in go_live_problems(c))
    equity_rows(tmp_path, "paper", [100, 101, 102, 103, 104, 105])
    write_state(c.__class__.from_dict({"account_name": "paper", "state_dir": c.state_dir}))
    assert go_live_problems(c) == []
    check_go_live(c)                                                            # passes
    equity_rows(tmp_path, "paper", [100, 101, 85, 90, 95, 99])
    assert any("drawdown" in p for p in go_live_problems(c))
    equity_rows(tmp_path, "paper", [100, 101, 102, 103, 104, 105])
    write_state(c.__class__.from_dict({"account_name": "paper", "state_dir": c.state_dir}),
                retired={"reason": "loss"})
    assert any("retired" in p for p in go_live_problems(c))
    write_state(c.__class__.from_dict({"account_name": "paper", "state_dir": c.state_dir}))
    day = sb.load_equity(c.state_dir, "paper")["date"].iloc[-1]
    (Path(c.state_dir) / "paper" / "alerts.jsonl").write_text(
        json.dumps({"ts": f"{day}T15:20:00", "msg": "[paper] run failed: KeyError"}) + "\n")
    with pytest.raises(PermissionError, match="mismatch / run-failure"):
        check_go_live(c)


def test_go_live_config_is_strict(tmp_path):
    with pytest.raises(ValueError, match="Unknown keys in 'go_live'"):
        cfg(tmp_path, go_live={"paper_acount": "x"})
    with pytest.raises(ValueError):
        cfg(tmp_path, go_live={"max_paper_drawdown": 2})


# ── wiring in the deploy loop ───────────────────────────────────────────────
def test_run_accounts_records_equity_posts_since_start_and_runs_watchdog(tmp_path, monkeypatch):
    import trading.deploy.main as m
    c = cfg(tmp_path, "acct")
    path = tmp_path / "acct.yaml"
    import yaml
    path.write_text(yaml.safe_dump(c.to_dict()))
    sent, alerts = [], []
    monkeypatch.setattr(m, "_setup_logging", lambda cfg: None)

    class N:
        def __init__(self):
            self.state = {}

        def send(self, text):
            sent.append(text)
            return True

        def alert(self, msg, today=None):
            alerts.append(msg)

        def last_equity(self, a):
            return None

        def remember_equity(self, a, e):
            pass

        def get(self, k, default=None):
            return self.state.get(k, default)

        def set(self, k, v):
            self.state[k] = v
    n = N()
    monkeypatch.setattr(m, "make_notifier", lambda cfg: n)
    days = iter(["2026-12-15", "2026-12-16"])
    caps = iter([50000.0, 50500.0])

    def fake_run(cfg, phase, dry_run, force_time):
        cap = next(caps)
        return {"status": "done", "phase": "post-close", "date": next(days), "equity": cap,
                "capital": cap, "spy_close": 690.0 if cap == 50000 else 693.45, "risk_action": {}}
    monkeypatch.setattr(m, "run_once", fake_run)
    import trading.deploy.watchdog as wdm
    monkeypatch.setattr(wdm, "check", lambda now, cfgs, is_session, **kw: ["[watchdog] test alert"])
    assert m._run_accounts([str(path)], "auto", False, False) == 0
    assert m._run_accounts([str(path)], "auto", False, False) == 0
    df = sb.load_equity(c.state_dir, "acct")
    assert list(df["date"]) == ["2026-12-15", "2026-12-16"]
    assert "since start: +1.0% (SPY +0.5%)" in sent[-1]
    assert alerts == ["[watchdog] test alert", "[watchdog] test alert"]


def test_alerts_are_logged_per_account(tmp_path, monkeypatch):
    import trading.deploy.main as m
    c = cfg(tmp_path, "acct")

    class N:
        def alert(self, msg, today=None):
            return True
    monkeypatch.setattr(m, "make_notifier", lambda cfg: N())
    m.make_alert(c)("[acct] pre-close aborted: test")
    rec = json.loads((Path(c.state_dir) / "acct" / "alerts.jsonl").read_text())
    assert rec["msg"] == "[acct] pre-close aborted: test"


def test_trader_post_close_reports_date_and_spy(tmp_path):
    from trading.live.sim_broker import SimBroker
    from trading.live.trader import TargetSnapshot, Trader
    c = cfg(tmp_path, "t", risk={"stop_loss": None, "catastrophic_stop": None})
    broker = SimBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)
    broker.clock = dt.datetime.combine(WED, dt.time(16, 30))
    t = Trader(c, broker, lambda: TargetSnapshot(pd.Series(dtype=float), pd.Timestamp(WED),
                                                 pd.Timestamp(WED), pd.Series(dtype=float)))
    res = t.post_close(closes=pd.Series({"SPY": 690.5}))
    assert res["date"] == str(WED) and res["spy_close"] == 690.5
    rec = [json.loads(x) for x in (Path(c.state_dir) / "t" / "journal.jsonl").read_text().splitlines()]
    assert rec[-1]["event"] == "post_close" and rec[-1]["spy_close"] == 690.5


def test_watchdog_ignores_deadlines_before_the_account_or_research_existed(tmp_path):
    """Day one: accounts and the research agent set up at 13:30 must not report the
    morning pre-open or morning brief as missed; from the next day they count."""
    n = cfg(tmp_path, "n", strategy="news_regime", phases=("pre_open", "pre_close", "post_close"))
    d = Path(n.state_dir) / n.account_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps({}))
    journal(n, {"ts": f"{WED}T13:36:00", "event": "pre_close_dry_run"})
    briefs = tmp_path / "briefs"
    briefs.mkdir()
    t = dt.datetime.combine(WED, dt.time(14, 20))
    assert wd.check(t, [n], weekdays, briefs, tmp_path / "hb1") == []
    nxt = WED + dt.timedelta(days=1)
    out = wd.check(dt.datetime.combine(nxt, dt.time(9, 40)), [n], weekdays, briefs, tmp_path / "hb2")
    assert any("pre-open did not run" in x for x in out) and any("morning brief missing" in x for x in out)
    never = cfg(tmp_path, "never")                      # never ran at all: no missed-phase alerts
    assert wd.check(dt.datetime.combine(nxt, dt.time(17, 30)), [never], weekdays, briefs,
                    tmp_path / "hb3") == []
