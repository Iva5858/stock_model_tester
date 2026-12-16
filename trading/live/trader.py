"""The daily trading loop, in two phases that mirror the backtest engine.

pre_close (about 15:00-15:48 ET on a trading day)
    1. refuse if the kill switch is on, the account is blocked, the day is
       not a session, or the phase already ran today;
    2. get the strategy's target from data through the *previous* close
       (the backtest's ``execution_lag=1``);
    3. trade only if the strategy rebalanced on that close, or the risk
       overlay asked for an exit / liquidation / re-sync (as in the engine);
    4. pass the target through ``RiskManager.filter_target`` (state from
       earlier closes only), plan whole-share orders, run fat-finger and
       turnover checks, cancel stale orders, submit market-on-close orders.

post_close (after 16:00 ET)
    5. read fills / positions / equity, update entry prices (``on_fill``);
    6. ``RiskManager.on_close`` judges today's close; any exit it demands is
       stored and executed by tomorrow's pre_close (lag 1, as backtested);
    7. place broker-side catastrophic stops as a fail-safe; save state.

Every step is written to an append-only JSONL journal. This module imports
only ``trading.core`` and ``trading.live``; the strategy is injected as a
``target_fn`` callable by ``trading.deploy``.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from trading.core.config import TradingConfig
from trading.core.orders import OrderCheckError, check_orders, current_weights, plan_orders
from trading.core.risk import RiskManager

from .broker import BaseBroker

log = logging.getLogger("trading")


@dataclass
class TargetSnapshot:
    """What the strategy wants, as of the latest close it has seen."""
    weights: pd.Series            # latest target row (weights of capital)
    decided_at: pd.Timestamp      # close on which that target was decided
    data_through: pd.Timestamp    # latest close in the data
    prices: pd.Series             # latest closes (used to size orders)


class Journal:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **data) -> None:
        rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "event": event, **data}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


class Trader:
    def __init__(self, cfg: TradingConfig, broker: BaseBroker,
                 target_fn: Callable[[], TargetSnapshot],
                 closes_fn: Callable[[], pd.Series] | None = None,
                 alert_fn: Callable[[str], None] | None = None,
                 split_fn: Callable[[list[str], dt.date], dict[str, float]] | None = None):
        self.cfg = cfg
        self.broker = broker
        self.target_fn = target_fn
        self.closes_fn = closes_fn
        self.split_fn = split_fn or (lambda symbols, day: {})
        self.alert = alert_fn or (lambda msg: log.warning("ALERT: %s", msg))
        self.dir = Path(cfg.state_dir) / cfg.account_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.journal = Journal(self.dir / "journal.jsonl")
        self.state = self._load()
        self.risk = (RiskManager.from_dict({"limits": cfg.risk.__dict__, "state": self.state["risk"]})
                     if self.state.get("risk") else RiskManager(cfg.risk))

    # ── state ──────────────────────────────────────────────────────────────
    def _load(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"risk": None, "pending": {"exit": [], "liquidate": False, "resync": False},
                "last_pre_close": None, "last_post_close": None, "positions_before": {},
                "last_traded_target_date": None, "reserve": None, "positions_after_close": None,
                "split_adjusted": {}}

    def _save(self) -> None:
        self.state["risk"] = self.risk.to_dict()["state"]
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        tmp.replace(self.state_path)            # atomic: never a half-written state file

    def kill_switch_on(self) -> bool:
        return Path(self.cfg.checks.kill_switch_file).exists()

    def capital(self, equity: float) -> float:
        """The strategy's sleeve: account equity minus a reserve fixed on the
        first run (from ``capital.fraction`` / ``capital.max_capital``). Gains
        and losses stay in the sleeve, so the risk overlay sees them; cash
        flows go to the reserve (``record_flow``)."""
        if self.state.get("reserve") is None:
            cap = equity * self.cfg.capital.fraction
            if self.cfg.capital.max_capital is not None:
                cap = min(cap, self.cfg.capital.max_capital)
            self.state["reserve"] = equity - cap
        return equity - self.state["reserve"]

    def record_flow(self, amount: float) -> None:
        """A deposit (+) or withdrawal (-) outside the strategy."""
        if self.state.get("reserve") is not None:
            self.state["reserve"] += amount
        self._save()
        self.journal.write("cash_flow", amount=amount, reserve=self.state.get("reserve"))

    # ── phase 1 ────────────────────────────────────────────────────────────
    def pre_close(self, dry_run: bool = False, force_time: bool = False) -> dict:
        ses = self.broker.session()
        today = ses.now_et.date()
        acct_name = self.cfg.account_name

        def stop(reason, level="info", **extra):
            self.journal.write("pre_close_skipped", reason=reason, **extra)
            if level == "alert":
                self.alert(f"[{self.cfg.account_name}] pre-close aborted: {reason}")
            return {"status": "skipped", "reason": reason, **extra}

        if self.kill_switch_on():
            return stop("kill switch file present", "alert")
        if not ses.is_trading_day:
            return stop("not a trading day")
        if self.state.get("last_pre_close") == str(today):
            return stop("already ran today")
        if not force_time:
            mins_to_close = (ses.close_et - ses.now_et).total_seconds() / 60
            if mins_to_close > self.cfg.checks.pre_close_window_start_min:
                return stop(f"too early ({mins_to_close:.0f} min to close)")
            if mins_to_close < self.cfg.checks.pre_close_cutoff_min:
                return stop(f"too late for MOC ({mins_to_close:.0f} min to close)", "alert")
        acct = self.broker.account()
        if acct.trading_blocked:
            return stop("account blocked by broker", "alert")

        snap = self.target_fn()
        if (self.cfg.checks.require_previous_session_data and ses.previous_session is not None
                and snap.data_through.date() != ses.previous_session):
            return stop(f"stale data: latest close {snap.data_through.date()}, expected "
                        f"{ses.previous_session}", "alert")

        if hasattr(self.broker, "apply_splits"):        # simulator: apply today's splits itself
            held = [k for k, v in self.broker.positions().items() if v]
            todays = {k: v for k, v in self.split_fn(held, today).items()
                      if self.state["split_adjusted"].get(k) != str(today)}
            if todays:
                self.broker.apply_splits(todays)
        positions = self.broker.positions()
        cap = self.capital(acct.equity)
        prices = snap.prices.copy()
        try:
            live = self.broker.latest_prices(sorted(set(positions) | set(snap.weights.index[snap.weights.abs() > 1e-9])))
        except Exception as e:                            # fall back to the last close
            live = {}
            self.journal.write("latest_prices_failed", error=str(e))
        for k, v in live.items():
            if v and v > 0:
                prices[k] = v
        frozen = []                                       # split today and no live price: don't trade it

        # Reconcile with what we held at the last close: splits rescale the
        # quantity (price must be rescaled too); a vanished long means the
        # broker-side catastrophic stop fired. Anything else is unexplained.
        expected = self.state.get("positions_after_close")
        if expected is not None:
            diff = sorted(sym for sym in set(expected) | set(positions)
                          if abs(positions.get(sym, 0.0) - expected.get(sym, 0.0)) > 1e-9)
            splits = self.split_fn([d for d in diff if positions.get(d) and expected.get(d)], today) if diff else {}
            for sym in diff:
                have, had = positions.get(sym, 0.0), expected.get(sym, 0.0)
                ratio = splits.get(sym)
                if had and have and ratio and abs(have - had * ratio) <= max(1.0, 0.01 * have):
                    if sym not in live:
                        frozen.append(sym)
                    if self.state["split_adjusted"].get(sym) != str(today):
                        self.risk.adjust_for_split(sym, ratio)
                        self.state["split_adjusted"][sym] = str(today)
                    self.journal.write("split_reconciled", symbol=sym, ratio=ratio, qty=have)
                elif had > 0 and not have:
                    self.risk.register_external_exit(today, sym, "position closed outside the strategy "
                                                                 "(broker-side stop?)")
                    self.alert(f"[{acct_name}] {sym} was closed outside the strategy; cooldown applied")
                else:
                    self._save()
                    return stop(f"position mismatch for {sym}: broker {have:g}, expected {had:g} "
                                "(manual trade or unhandled corporate action); reconcile and rerun", "alert")
            self.state["positions_after_close"] = positions

        cur_w = current_weights(positions, prices, cap)
        pending = self.state["pending"]
        last_traded = self.state.get("last_traded_target_date")
        # trade any target newer than the last one traded: a missed day does not skip a rebalance
        rebalance = last_traded is None or snap.decided_at.date() > pd.Timestamp(last_traded).date()
        forced = bool(pending["exit"] or pending["liquidate"] or pending["resync"])
        if not (rebalance or forced):
            self.state["last_pre_close"] = str(today)
            self._save()
            self.journal.write("pre_close_hold", data_through=snap.data_through.date(),
                               last_rebalance=snap.decided_at.date())
            return {"status": "hold", "reason": "no rebalance today"}

        new = snap.weights.copy() if (rebalance or pending["resync"]) else cur_w.copy()
        if pending["liquidate"]:
            new[:] = 0.0
        for name in pending["exit"]:
            new[name] = 0.0
        new = self.risk.filter_target(today, new, cur_w)
        for sym in frozen:                                # hold exactly: no order for it today
            new[sym] = cur_w.get(sym, 0.0)
        try:
            orders = plan_orders(new, positions, prices, cap, self.cfg.orders)
            check_orders(orders, cap, self.cfg.orders)
        except OrderCheckError as e:
            return stop(f"order check failed: {e}", "alert")

        record = {"date": str(today), "capital": cap, "equity": acct.equity, "rebalance": rebalance,
                  "pending": pending, "target": {k: round(v, 5) for k, v in new[new.abs() > 1e-9].items()},
                  "orders": [o.to_dict() for o in orders], "dry_run": dry_run,
                  "live_money": self.broker.is_live_money}
        if dry_run:
            self.journal.write("pre_close_dry_run", **record)
            return {"status": "dry_run", **record}

        # the data refresh can take minutes: re-check the MOC cutoff right before sending
        if not force_time:
            ses2 = self.broker.session()
            if (ses2.close_et - ses2.now_et).total_seconds() / 60 < self.cfg.checks.pre_close_cutoff_min:
                return stop("too late for MOC after computing the signal", "alert")
        cancelled = self.broker.cancel_all(prefix=acct_name)   # only this account's orders and stops
        for _ in range(30):                                      # cancellation is asynchronous
            if not self.broker.open_orders(prefix=acct_name):
                break
            time.sleep(1)
        else:
            return stop("open orders did not cancel within 30s", "alert")
        tag = f"{acct_name}-{today:%m%d}-{dt.datetime.now():%H%M%S}"   # unique per attempt
        self.journal.write("pre_close_submitting", tag=tag, **record)
        results = self.broker.submit_moc(orders, tag) if orders else []
        errors = [r for r in results if r["error"]]
        self.state.update(last_pre_close=str(today), positions_before=positions,
                          pending={"exit": [], "liquidate": False, "resync": False})
        if rebalance:
            self.state["last_traded_target_date"] = str(snap.decided_at.date())
        self._save()
        self.journal.write("pre_close_submitted", cancelled=cancelled, results=results, **record)
        if errors:
            self.alert(f"[{acct_name}] {len(errors)} of {len(results)} orders rejected: "
                       + "; ".join(f"{e['symbol']}: {e['error']}" for e in errors[:5]))
        return {"status": "submitted", "results": results, **record}

    # ── phase 2 ────────────────────────────────────────────────────────────
    def post_close(self, closes: pd.Series | None = None, force_time: bool = False) -> dict:
        ses = self.broker.session()
        today = ses.now_et.date()
        if not ses.is_trading_day:
            return {"status": "skipped", "reason": "not a trading day"}
        if self.state.get("last_post_close") == str(today):
            return {"status": "skipped", "reason": "already ran today"}
        if not force_time and ses.now_et < ses.close_et + dt.timedelta(minutes=self.cfg.checks.post_close_delay_min):
            return {"status": "skipped", "reason": "market not closed yet"}

        closes = closes if closes is not None else (self.closes_fn() if self.closes_fn else None)
        if closes is None or closes.empty:
            self.alert(f"[{self.cfg.account_name}] post-close: no closing prices")
            return {"status": "skipped", "reason": "no closes"}
        if hasattr(self.broker, "settle"):          # local simulator: fill today's MOC orders
            self.broker.settle(closes)
        acct = self.broker.account()
        positions = self.broker.positions()
        cap = self.capital(acct.equity)
        planned_exits = set()
        if self.state.get("last_pre_close") == str(today):
            planned_exits = {s for s, q in (self.state.get("positions_before") or {}).items()
                             if q and not positions.get(s)}
        for sym in list(self.risk.state.positions):
            if not positions.get(sym) and sym not in planned_exits:
                self.risk.register_external_exit(today, sym, "position closed outside the strategy "
                                                             "(broker-side stop?)")
                self.alert(f"[{self.cfg.account_name}] {sym} closed outside the strategy; cooldown applied")
        before = current_weights(self.state.get("positions_before") or {}, closes, cap)
        after = current_weights(positions, closes, cap)
        if self.state.get("last_pre_close") == str(today):
            self.risk.on_fill(closes, before, after)
        if cap <= 0:
            self.alert(f"[{self.cfg.account_name}] strategy sleeve is {cap:,.2f}; check reserve/flows")
            return {"status": "skipped", "reason": "non-positive sleeve"}
        act = self.risk.on_close(today, closes, after, cap)
        self.state["pending"] = {"exit": sorted(set(self.state["pending"]["exit"]) | set(act["exit"])),
                                 "liquidate": self.state["pending"]["liquidate"] or act["liquidate"],
                                 "resync": self.state["pending"]["resync"] or act["resync"]}
        self.state["last_post_close"] = str(today)
        self.state["positions_before"] = positions
        self.state["positions_after_close"] = positions
        self._save()                       # risk decisions are safe on disk before touching stops
        stops, stop_errors = [], []
        cat = self.cfg.risk.catastrophic_stop
        if cat is not None:
            try:
                self.broker.cancel_protective_stops(self.cfg.account_name)   # replace, never stack
            except Exception as e:
                stop_errors.append(f"cancel: {e}")
            for sym, q in positions.items():
                pos = self.risk.state.positions.get(sym)
                if q > 0 and pos:
                    try:
                        oid = self.broker.place_protective_stop(
                            sym, q, pos["entry"] * (1 - cat), f"{self.cfg.account_name}-stop-{today:%m%d}")
                        if oid:
                            stops.append(sym)
                    except Exception as e:
                        stop_errors.append(f"{sym}: {e}")
            if stop_errors:
                self.alert(f"[{self.cfg.account_name}] protective stops: {stop_errors[:5]}")
        events = [e.__dict__ for e in self.risk.events]
        self.journal.write("post_close", equity=acct.equity, capital=cap, positions=positions,
                           risk_action=act, risk_events=events, protective_stops=stops)
        if act["exit"] or act["liquidate"]:
            self.alert(f"[{self.cfg.account_name}] risk action for next session: {act}")
        return {"status": "done", "risk_action": act, "equity": acct.equity, "events": events}
