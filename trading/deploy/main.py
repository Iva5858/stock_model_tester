"""Production entry point.

Account files live in trading/deploy/accounts/ (production.yaml is only a
template). Commands without --config act on every account file.

    python -m trading.deploy.main run --phase auto           # every account: whatever is due
    python -m trading.deploy.main run --config A.yaml --phase pre-close --dry-run --force-time
    python -m trading.deploy.main daemon                     # cloud VM / Docker: loop forever
    python -m trading.deploy.main status                     # every account (or --config A.yaml)
    python -m trading.deploy.main kill on|off                # shared kill switch
    python -m trading.deploy.main retire status              # every account
    python -m trading.deploy.main retire off --config A.yaml       # one account, required
    python -m trading.deploy.main flow --amount -500 --config A.yaml   # one account, required
    python -m trading.deploy.main backtest-risk --config A.yaml    # overlay vs no overlay
    python -m trading.deploy.main notify-test                       # Slack / Discord hookup
    python -m trading.deploy.main scoreboard [--post]               # weekly table of all accounts
    python -m trading.deploy.main health [--days 5]                 # PASS/FAIL ops check

``--phase auto`` decides from the exchange clock what (if anything) is due,
so the scheduler can simply call it every few minutes: on this Mac via
launchd, on a VM via the ``daemon`` loop or cron. Every phase is idempotent
per day.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sys
import time
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from trading.core.config import TradingConfig  # noqa: E402


def _raise_open_file_limit(want: int = 10240) -> int:
    """launchd starts jobs with a soft limit of 256 open files; yfinance's threaded
    batch downloads need more, and then fail with "Too many open files" (50 of 500
    tickers had no close on 2026-12-18). Raise the soft limit up to the hard limit."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        for n in (target, 4096, 2048):
            if n <= soft:
                return soft
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (n, hard))
                return n
            except (ValueError, OSError):
                continue
        return soft
    except Exception:
        return -1


_raise_open_file_limit()

DEFAULT_CONFIG = "trading/deploy/production.yaml"
ACCOUNTS_DIR = Path("trading/deploy/accounts")
SECRETS = Path("trading/deploy/.secrets.env")
log = logging.getLogger("trading")


def _setup_logging(cfg: TradingConfig) -> None:
    d = Path(cfg.state_dir)
    d.mkdir(parents=True, exist_ok=True)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.StreamHandler(), logging.FileHandler(d / "trader.log")):
            h.setFormatter(fmt)
            log.addHandler(h)
        log.setLevel(logging.INFO)


def _account_configs(paths: tuple[str, ...]) -> list[str]:
    """Explicit --config paths, else every account file in trading/deploy/accounts/."""
    if paths:
        return list(paths)
    found = sorted(str(p) for p in ACCOUNTS_DIR.glob("*.yaml"))
    if not found:
        raise click.UsageError(f"no account files in {ACCOUNTS_DIR}/ and no --config given")
    return found


def load_secrets(path: Path = SECRETS) -> None:
    """KEY=VALUE lines into the environment (never overrides what is already set)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_notifier(cfg: TradingConfig):
    from trading.deploy.notify import Notifier
    return Notifier(os.environ.get(cfg.alert_webhook_env),
                    state_file=Path(cfg.state_dir) / "notify_state.json")


def _log_alert(cfg: TradingConfig, msg: str) -> None:
    """Every alert is kept per account (alerts.jsonl), even when Discord dedupes it."""
    try:
        d = Path(cfg.state_dir) / cfg.account_name
        d.mkdir(parents=True, exist_ok=True)
        with (d / "alerts.jsonl").open("a") as f:
            f.write(json.dumps({"ts": dt.datetime.now().isoformat(timespec="seconds"), "msg": msg}) + "\n")
    except Exception:
        log.exception("could not log alert")


def make_alert(cfg: TradingConfig):
    """Slack / Discord alert, sent at most once per day per distinct message."""
    notifier = make_notifier(cfg)

    def alert(msg: str) -> None:
        _log_alert(cfg, msg)
        notifier.alert(msg)
    return alert


def _make_broker(cfg: TradingConfig):
    """The account's broker (no go-live gate: callers that trade check it first)."""
    from trading.live import get_broker_class
    b = cfg.broker
    if b.name == "sim":
        return get_broker_class("sim")(Path(b.sim_state_file), b.sim_starting_cash)
    return get_broker_class(b.name)(mode=b.mode)


def build_trader(cfg: TradingConfig, refresh: bool = True):
    from trading.deploy.signals import make_closes_fn, make_opens_fn, make_target_fn, splits_today
    from trading.live.trader import Trader

    b = cfg.broker
    if b.mode == "live":                       # real money: a clean paper record first
        from trading.deploy.golive import check_go_live
        check_go_live(cfg)
    broker = _make_broker(cfg)
    today = broker.session().now_et.date()
    trader = Trader(cfg, broker, make_target_fn(cfg, today, refresh=refresh),
                    alert_fn=make_alert(cfg), split_fn=splits_today)
    held = lambda: set(broker.positions()) | {o["symbol"] for o in broker.open_orders()}  # noqa: E731
    trader.closes_fn = make_closes_fn(held, today)
    trader.opens_fn = make_opens_fn(held, today)   # today's opens fill the simulator's market-on-open orders
    return trader


def _due_phase(trader) -> str | None:
    ses = trader.broker.session()
    if not ses.is_trading_day:
        return None
    today = str(ses.now_et.date())
    c = trader.cfg.checks
    phases = trader.cfg.schedule.phases
    if "pre_open" in phases and ses.open_et is not None and trader.state.get("last_pre_open") != today:
        to_open = (ses.open_et - ses.now_et).total_seconds() / 60
        if c.pre_open_cutoff_min <= to_open <= c.pre_open_window_start_min:
            return "pre-open"
    mins = (ses.close_et - ses.now_et).total_seconds() / 60
    if ("pre_close" in phases and c.pre_close_cutoff_min <= mins <= c.pre_close_window_start_min
            and trader.state.get("last_pre_close") != today):
        return "pre-close"
    if "post_close" in phases and mins <= -c.post_close_delay_min and trader.state.get("last_post_close") != today:
        return "post-close"
    return None


def run_once(cfg: TradingConfig, phase: str, dry_run: bool, force_time: bool) -> dict:
    trader = build_trader(cfg)
    if phase == "auto":
        phase = _due_phase(trader) or "none"
    if phase == "none":
        return {"status": "nothing due", "phase": phase}
    if phase == "pre-open":
        return {**trader.pre_open(dry_run=dry_run, force_time=force_time), "phase": phase}
    if phase == "pre-close":
        return {**trader.pre_close(dry_run=dry_run, force_time=force_time), "phase": phase}
    if phase == "post-close":
        if dry_run:
            return {"status": "dry_run", "phase": phase,
                    "reason": "post-close changes state; not run in dry-run"}
        return {**trader.post_close(force_time=force_time), "phase": phase}
    raise click.BadParameter(f"unknown phase {phase}")


@click.group()
def cli():
    """Production trading (paper by default)."""


def _cfg(path) -> TradingConfig:
    load_secrets()
    cfg = TradingConfig.load(path)
    _setup_logging(cfg)
    return cfg


def _run_accounts(paths, phase, dry_run, force_time, quiet_idle=False) -> int:
    from trading.deploy.notify import digest, format_post_close, format_pre_close
    from trading.deploy.scoreboard import load_equity, metrics, record_equity, since_start_text
    failures = 0
    lines: dict[str, list[str]] = {}
    notifier = None
    cfgs = []
    for path in paths:
        cfg = _cfg(path)
        cfgs.append(cfg)
        notifier = notifier or make_notifier(cfg)
        try:
            res = run_once(cfg, phase, dry_run, force_time)
        except PermissionError as e:              # e.g. no Alpaca keys yet: skip, don't alert-spam
            log.info("[%s] skipped: %s", cfg.account_name, e)
            if "go-live gate" in str(e):           # a live account held back: the owner must know
                make_alert(cfg)(f"[{cfg.account_name}] {e}")
            res = {"status": "skipped", "reason": str(e)}
        except Exception as e:
            failures += 1
            make_alert(cfg)(f"[{cfg.account_name}] run failed: {type(e).__name__}: {e}")
            log.exception("[%s] run failed", cfg.account_name)
            continue
        if not (quiet_idle and res.get("status") in ("nothing due", "skipped")):
            log.info("[%s] %s", cfg.account_name, json.dumps(res, default=str)[:3000])
        ran = res.get("phase")
        try:
            if ran in ("pre-open", "pre-close"):
                lines.setdefault(ran, []).append(format_pre_close(cfg.account_name, res))
            elif ran == "post-close" and res.get("status") == "done":
                prev = notifier.last_equity(cfg.account_name)
                since = None
                if res.get("date") and res.get("capital") is not None:
                    record_equity(cfg.state_dir, cfg.account_name, res["date"], res["equity"],
                                  res["capital"], res.get("spy_close"))
                    since = since_start_text(metrics(load_equity(cfg.state_dir, cfg.account_name)))
                lines.setdefault(ran, []).append(format_post_close(cfg.account_name, res, prev, since))
                notifier.remember_equity(cfg.account_name, float(res["equity"]))
        except Exception:                          # formatting must never fail a run
            log.exception("[%s] could not format notification", cfg.account_name)
    if notifier is not None and not dry_run:
        for ran, ls in lines.items():
            msg = digest(ran, ls)
            if msg:
                notifier.send(msg)
        _weekly_scoreboard(cfgs, notifier)
        if phase == "auto":
            _watchdog(cfgs, notifier)
    return failures


def _weekly_scoreboard(cfgs, notifier) -> None:
    """Fridays after the post-close: one scoreboard post per week."""
    try:
        from trading.deploy.scoreboard import format_discord, scoreboard, week_key, weekly_post_due
        from trading.live.calendar import now_et
        now = now_et()
        if cfgs and weekly_post_due(now, notifier.get("scoreboard_week")):
            rows = scoreboard(cfgs[0].state_dir, [c.account_name for c in cfgs])
            if notifier.send(format_discord(rows, now.date())):
                notifier.set("scoreboard_week", week_key(now))
    except Exception:                           # reporting must never fail a run
        log.exception("weekly scoreboard failed")


def _watchdog(cfgs, notifier) -> None:
    try:
        from trading.deploy.watchdog import check
        from trading.live.calendar import is_session, now_et
        now = now_et()
        for msg in check(now, cfgs, is_session, heartbeat=Path(cfgs[0].state_dir) / "heartbeat"):
            notifier.alert(msg, now.date())
    except Exception:
        log.exception("watchdog failed")


@cli.command()
@click.option("--config", "config_paths", multiple=True,
              help="Account file(s). Default: every *.yaml in trading/deploy/accounts/.")
@click.option("--phase", type=click.Choice(["auto", "pre-open", "pre-close", "post-close"]), default="auto")
@click.option("--dry-run", is_flag=True, help="Compute and log orders; submit nothing.")
@click.option("--force-time", is_flag=True, help="Ignore the time-of-day window (testing).")
def run(config_paths, phase, dry_run, force_time):
    """Run whatever phase is due (or the one named) for each account."""
    load_secrets()
    if _run_accounts(_account_configs(config_paths), phase, dry_run, force_time):
        raise SystemExit(1)


@cli.command()
@click.option("--config", "config_paths", multiple=True)
@click.option("--every", default=300, show_default=True, help="Seconds between checks.")
def daemon(config_paths, every):
    """Loop forever, running whatever phase is due (for a cloud VM / container)."""
    load_secrets()
    paths = _account_configs(config_paths)
    log.info("daemon started for %s", paths)
    while True:
        _run_accounts(paths, "auto", dry_run=False, force_time=False, quiet_idle=True)
        time.sleep(every)


@cli.command("scoreboard")
@click.option("--config", "config_paths", multiple=True,
              help="Account file(s). Default: every *.yaml in trading/deploy/accounts/.")
@click.option("--post", is_flag=True, help="Also post it to Slack / Discord.")
def scoreboard_cmd(config_paths, post):
    """Is it making money? Each account since its start, against SPY over the same days."""
    from trading.deploy.scoreboard import format_discord, format_table, scoreboard
    cfgs = [_cfg(p) for p in _account_configs(config_paths)]
    rows = scoreboard(cfgs[0].state_dir, [c.account_name for c in cfgs])
    click.echo(format_table(rows))
    if post:
        ok = make_notifier(cfgs[0]).send(format_discord(rows))
        click.echo("posted" if ok else "not posted (no webhook or send failed)")


@cli.command()
@click.option("--config", "config_paths", multiple=True,
              help="Account file(s). Default: every *.yaml in trading/deploy/accounts/.")
@click.option("--days", default=5, show_default=True, help="Trading sessions to review.")
def health(config_paths, days):
    """Review the last few sessions: phases run, orders, rejects, alerts, errors, briefs."""
    from trading.deploy.watchdog import health_report
    from trading.live.calendar import is_session, now_et
    cfgs = [_cfg(p) for p in _account_configs(config_paths)]
    text, ok = health_report(cfgs, now_et(), days, is_session)
    click.echo(text)
    if not ok:
        raise SystemExit(1)


@cli.command("discord-bot")
@click.option("--print", "print_only", type=click.Choice(["strategies", "status"]), default=None,
              help="Print one answer here instead of connecting (no token needed).")
def discord_bot_cmd(print_only):
    """Jordan as a read-only Discord bot: /strategies and /status (see trading/deploy/discord_bot.py)."""
    from trading.deploy import discord_bot
    if print_only == "strategies":
        click.echo(discord_bot.strategies_text(ACCOUNTS_DIR))
        return
    if print_only == "status":
        click.echo(discord_bot.status_text(ACCOUNTS_DIR))
        return
    load_secrets()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not os.environ.get("DISCORD_BOT_TOKEN"):
        click.echo("DISCORD_BOT_TOKEN is not set in trading/deploy/.secrets.env: the Discord bot is off.")
        return                                   # exit 0: launchd does not restart it
    discord_bot.run_bot(ACCOUNTS_DIR)


@cli.command("notify-test")
@click.option("--config", "config_path", default=None, help="Defaults to the first account file.")
def notify_test(config_path):
    """Send a test message to the Slack / Discord webhook."""
    cfg = _cfg(config_path or _account_configs(())[0])
    n = make_notifier(cfg)
    if not n.enabled:
        raise click.ClickException(f"{cfg.alert_webhook_env} is not set in {SECRETS}")
    ok = n.send(f"✅ Jordan here, connected via {n.kind}. Alerts and daily trading digests will post in this channel.")
    click.echo(f"sent to {n.kind}" if ok else "failed: see the log line above")
    if not ok:
        raise SystemExit(1)


@cli.command()
@click.option("--config", "config_paths", multiple=True, help="Default: every account file.")
def status(config_paths):
    """Account, positions, risk state and the last journal entries."""
    for i, path in enumerate(_account_configs(config_paths)):
        if i:
            click.echo("")
        _status_one(_cfg(path))


def _status_one(cfg: TradingConfig) -> None:
    b = cfg.broker
    broker = _make_broker(cfg)
    acct = broker.account()
    click.echo(f"account {cfg.account_name}  broker {b.name} ({b.mode})  equity ${acct.equity:,.2f}  "
               f"cash ${acct.cash:,.2f}  kill switch: {'ON' if Path(cfg.checks.kill_switch_file).exists() else 'off'}")
    for s, q in sorted(broker.positions().items()):
        click.echo(f"  {s:<6} {q:>10g}")
    d = Path(cfg.state_dir) / cfg.account_name
    st = d / "state.json"
    if st.exists():
        state = json.loads(st.read_text())
        click.echo(f"last pre-open {state.get('last_pre_open')}  pre-close {state.get('last_pre_close')}  "
                   f"post-close {state.get('last_post_close')}  pending {state.get('pending')}")
        if state.get("retired"):
            r = state["retired"]
            click.echo(f"RETIRED on {r['date']}: {r['reason']}  (clear with: retire off)")
    j = d / "journal.jsonl"
    if j.exists():
        for line in j.read_text().splitlines()[-5:]:
            rec = json.loads(line)
            click.echo(f"  {rec['ts']}  {rec['event']}")


@cli.command()
@click.argument("action", type=click.Choice(["status", "off"]))
@click.option("--config", "config_paths", multiple=True,
              help="'status': default every account file. 'off': exactly one account file, required.")
def retire(action, config_paths):
    """Hard decommission: 'status' shows it, 'off' clears it (a human decision) and
    restarts the loss clock from the current sleeve."""
    if action == "off" and len(config_paths) != 1:
        raise click.UsageError("retire off needs exactly one --config trading/deploy/accounts/<account>.yaml")
    for path in _account_configs(config_paths):
        _retire_one(action, _cfg(path))


def _retire_one(action: str, cfg: TradingConfig) -> None:
    from trading.live.trader import Trader
    broker = _make_broker(cfg)
    t = Trader(cfg, broker, target_fn=lambda: None)
    cap = t.capital(broker.account().equity)
    r = t.retired()
    limits = f"limits: max_loss {cfg.retire.max_loss}, max_drawdown {cfg.retire.max_drawdown}"
    if action == "status":
        start, peak = t.state.get("start_capital"), t.state.get("peak_capital")
        click.echo(f"{cfg.account_name}: {'RETIRED ' + r['date'] + ': ' + r['reason'] if r else 'active'}; "
                   f"sleeve {cap:,.2f}, start {start}, peak {peak}; {limits}")
        return
    if not r:
        click.echo(f"{cfg.account_name} is not retired ({limits})")
        return
    t.unretire(cap)
    click.echo(f"{cfg.account_name} un-retired; loss clock restarts at {cap:,.2f}")


@cli.command()
@click.argument("state", type=click.Choice(["on", "off"]))
@click.option("--config", "config_path", default=None,
              help="Defaults to the first account file (all accounts share trading/state/KILL).")
def kill(state, config_path):
    """Kill switch: 'on' blocks all new orders (existing positions are kept)."""
    cfg = _cfg(config_path or _account_configs(())[0])
    p = Path(cfg.checks.kill_switch_file)
    if state == "on":
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"killed at {dt.datetime.now().isoformat()}\n")
    elif p.exists():
        p.unlink()
    click.echo(f"kill switch {state}")


@cli.command()
@click.option("--amount", type=float, required=True, help="Deposit (+) or withdrawal (-), in dollars.")
@click.option("--config", "config_path", required=True,
              help="The account file the flow belongs to, e.g. trading/deploy/accounts/<account>.yaml.")
def flow(amount, config_path):
    """Record a deposit/withdrawal so it is not mistaken for a gain/loss."""
    cfg = _cfg(config_path)
    from trading.live.trader import Trader
    Trader(cfg, broker=None, target_fn=None).record_flow(amount)
    click.echo(f"recorded cash flow {amount:+,.2f}")


@cli.command("backtest-risk")
@click.option("--config", "config_path", default=DEFAULT_CONFIG, show_default=True)
@click.option("--start", default="2003-01-01", show_default=True)
@click.option("--end", default="2017-12-31", show_default=True,
              help="Default stops at the development period: no tuning on the holdout.")
def backtest_risk(config_path, start, end):
    """Backtest the configured strategy with and without the configured risk limits."""
    import warnings
    warnings.filterwarnings("ignore")
    from dataclasses import replace

    from data import get_universe
    from experiments.providers import get_signal_provider
    from strategy.engine import EngineConfig
    from strategy.library import get_strategy
    from trading.backtest.compare import compare_overlays
    from trading.core.risk import RiskLimits

    cfg = _cfg(config_path)
    cls = get_strategy(cfg.strategy.name)
    strat = cls(**cfg.strategy.params)
    panel = get_universe(cfg.strategy.universe or cls.default_universe, start="2000-01-01", end=None)
    panel = panel.slice(None, end)
    inputs = {"execution_lag": 1}
    for req in strat.requires:
        inputs[req], _ = get_signal_provider(req)(panel, execution_lag=1)
    sig = strat.generate(panel, inputs)
    caps_only = replace(cfg.risk, stop_loss=None, trailing_stop=None, portfolio_drawdown_limit=None,
                        daily_loss_limit=None)
    table, _ = compare_overlays(sig, panel, {"caps_only": caps_only, "configured": cfg.risk,
                                             "stops_only": replace(RiskLimits.disabled(), stop_loss=cfg.risk.stop_loss)},
                                EngineConfig(cost_bps=5.0), start=start, end=end)
    click.echo(f"\n{strat.label()} on {panel.name}, {start}..{end} (development period)\n")
    click.echo(table.round(3).to_string())


if __name__ == "__main__":
    cli()
