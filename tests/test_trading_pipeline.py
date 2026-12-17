"""Production pipeline: order planning, safety gates, and a simulated multi-day run."""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from trading.core.config import OrderConfig, TradingConfig  # noqa: E402
from trading.core.orders import OrderCheckError, check_orders, plan_orders  # noqa: E402
from trading.live.alpaca_broker import AlpacaBroker  # noqa: E402
from trading.live.sim_broker import SimBroker  # noqa: E402
from trading.live.trader import TargetSnapshot, Trader  # noqa: E402


def test_planner_rounds_toward_current_and_sells_first():
    px = pd.Series({"A": 30.0, "B": 7.0, "C": 50.0})
    orders = plan_orders(pd.Series({"A": 0.5, "B": 0.2}), {"C": 10}, px, 1000.0, OrderConfig())
    assert [(o.symbol, o.side, o.qty) for o in orders] == [("C", "sell", 10), ("A", "buy", 16), ("B", "buy", 28)]
    assert sum(o.notional for o in orders if o.side == "buy") <= 0.7 * 1000 + 1e-9


def test_planner_refuses_shorts_and_missing_prices():
    with pytest.raises(OrderCheckError):
        plan_orders(pd.Series({"A": -0.1}), {}, pd.Series({"A": 10.0}), 1000.0, OrderConfig())
    with pytest.raises(OrderCheckError):
        plan_orders(pd.Series({"A": 0.1}), {}, pd.Series({"B": 10.0}), 1000.0, OrderConfig())


def test_fat_finger_and_turnover_guards():
    cfg = OrderConfig(max_order_notional=100)
    orders = plan_orders(pd.Series({"A": 0.5}), {}, pd.Series({"A": 10.0}), 1000.0, cfg)
    with pytest.raises(OrderCheckError):
        check_orders(orders, 1000.0, cfg)


def test_config_rejects_typos_and_leverage():
    with pytest.raises(ValueError):
        TradingConfig.from_dict({"risk": {"stop_los": 0.1}})
    with pytest.raises(ValueError):
        TradingConfig.from_dict({"orders": {"max_order": 1}})
    cfg = TradingConfig.from_dict({"risk": {"max_gross_exposure": 1.5}})
    with pytest.raises(ValueError):
        cfg.validate()


def test_live_money_needs_env_confirmation(monkeypatch):
    monkeypatch.delenv("TRADING_LIVE_CONFIRM", raising=False)
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    with pytest.raises(PermissionError):
        AlpacaBroker(mode="live")


def test_production_yaml_loads():
    cfg = TradingConfig.load(Path(__file__).parent.parent / "trading/deploy/production.yaml")
    assert cfg.broker.mode == "paper"


def test_every_account_config_loads():
    """The scheduled accounts: each parses, names a registered strategy, is
    paper-only, and owns its account name and simulator state file."""
    from strategy.library import get_strategy
    files = sorted((Path(__file__).parent.parent / "trading/deploy/accounts").glob("*.yaml"))
    assert files
    cfgs = [TradingConfig.load(f) for f in files]
    for f, cfg in zip(files, cfgs):
        get_strategy(cfg.strategy.name)
        assert cfg.broker.mode == "paper", f.name
    exempt = {"SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLC", "XLRE"}
    template = TradingConfig.load(files[0].parent.parent / "production.yaml")
    for f, cfg in zip(files + [Path("production.yaml")], cfgs + [template]):
        assert set(cfg.risk.exempt_from_position_cap) == exempt, f.name   # SPY + all 11 sector ETFs
    names = [c.account_name for c in cfgs]
    assert len(set(names)) == len(names)
    sims = [c.broker.sim_state_file for c in cfgs if c.broker.name == "sim"]
    assert len(set(sims)) == len(sims)


# ── simulated multi-day run ───────────────────────────────────────────────────
class World:
    """Prices by day plus a strategy that always wants 50% A / 40% B (rebalances daily)."""
    def __init__(self):
        self.days = list(pd.bdate_range("2024-03-04", periods=6))
        self.px = pd.DataFrame({"A": [100, 100, 100, 80, 80, 80], "B": [50, 50, 50, 50, 50, 50]},
                               index=self.days, dtype=float)
        self.i = 1

    def target(self):
        prev = self.days[self.i - 1]
        return TargetSnapshot(pd.Series({"A": 0.5, "B": 0.4}), prev, prev, self.px.loc[prev])


@pytest.fixture
def setup(tmp_path):
    w = World()
    cfg = TradingConfig.from_dict({
        "account_name": "t", "state_dir": str(tmp_path / "state"),
        "broker": {"name": "sim"}, "capital": {"fraction": 1.0, "max_capital": 10000},
        "risk": {"stop_loss": 0.15, "max_position_weight": 0.6, "daily_loss_limit": None,
                 "portfolio_drawdown_limit": None, "catastrophic_stop": None},
        "checks": {"kill_switch_file": str(tmp_path / "KILL")},
    })
    broker = SimBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)

    def make():
        return Trader(cfg, broker, w.target)   # a fresh process each phase: state from disk

    def day(i, dry=False):
        w.i = i
        broker.clock = dt.datetime.combine(w.days[i].date(), dt.time(15, 20))
        pre = make().pre_close(dry_run=dry)
        broker.settle(w.px.loc[w.days[i]])
        broker.clock = dt.datetime.combine(w.days[i].date(), dt.time(16, 30))
        post = make().post_close(closes=w.px.loc[w.days[i]])
        return pre, post
    return w, cfg, broker, make, day, tmp_path


def test_end_to_end_stop_loss_cycle(setup):
    w, cfg, broker, make, day, tmp = setup
    pre, post = day(1)
    assert pre["status"] == "submitted" and broker.positions() == {"A": 50, "B": 80}
    day(2)
    pre, post = day(3)                                  # A closes at 80: -20% from entry 100
    assert post["risk_action"]["exit"] == ["A"]
    pre, _ = day(4)                                     # next session sells A, B stays
    a_orders = [(o["side"], o["qty"]) for o in pre["orders"] if o["symbol"] == "A"]
    assert a_orders == [("sell", 50)]                   # (B is trimmed to 40% of the smaller sleeve)
    assert "A" not in broker.positions()
    pre, _ = day(5)                                     # cooldown: strategy still wants A, not bought
    assert all(o["symbol"] != "A" for o in pre["orders"])


def test_gates_kill_switch_stale_data_and_idempotence(setup):
    w, cfg, broker, make, day, tmp = setup
    w.i = 1
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(15, 20))
    (tmp / "KILL").write_text("x")
    assert make().pre_close()["reason"] == "kill switch file present"
    (tmp / "KILL").unlink()
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(10, 0))
    assert "too early" in make().pre_close()["reason"]
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(15, 55))
    assert "too late" in make().pre_close()["reason"]
    broker.clock = dt.datetime.combine(w.days[2].date(), dt.time(15, 20))  # data still from day 0
    assert "stale data" in make().pre_close()["reason"]
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(15, 20))
    assert make().pre_close(dry_run=True)["status"] == "dry_run" and broker.positions() == {}
    assert make().pre_close()["status"] == "submitted"
    assert make().pre_close()["reason"] == "already ran today"


def test_cash_flow_goes_to_reserve(setup):
    w, cfg, broker, make, day, tmp = setup
    day(1)
    t = make()
    cap0 = t.capital(broker.account().equity)
    broker.st["cash"] += 5000
    t.record_flow(5000)
    assert make().capital(broker.account().equity) == pytest.approx(cap0)



def test_non_positive_sleeve_alerts_and_skips(setup):
    """A flow that leaves the sleeve at or below zero must alert and skip the
    post-close, not crash inside the weight calculation."""
    w, cfg, broker, make, day, tmp = setup
    day(1)
    make().record_flow(50_000)                  # recorded but never deposited: reserve > equity
    alerts = []
    w.i = 2
    broker.clock = dt.datetime.combine(w.days[2].date(), dt.time(16, 30))
    res = Trader(cfg, broker, w.target, alert_fn=alerts.append).post_close(closes=w.px.loc[w.days[2]])
    assert res == {"status": "skipped", "reason": "non-positive sleeve"}
    assert alerts and "sleeve" in alerts[0]

# ── regressions from the second review ────────────────────────────────────────
def _trader(cfg, broker, target, split_fn=None):
    return Trader(cfg, broker, target, split_fn=split_fn)


def test_missed_day_does_not_skip_rebalance(setup):
    w, cfg, broker, make, day, tmp = setup
    day(1)
    # the strategy re-decides on day 2's close but the machine is asleep on day 3;
    # on day 4 the target (decided day 2, newer than the last traded) must still trade
    snap = {"d": w.days[2]}

    def target():
        return TargetSnapshot(pd.Series({"A": 0.2, "B": 0.2}), snap["d"], w.days[3], w.px.loc[w.days[3]])
    broker.clock = dt.datetime.combine(w.days[4].date(), dt.time(15, 20))
    res = _trader(cfg, broker, target).pre_close()
    assert res["status"] == "submitted" and res["rebalance"]


def test_vanished_long_is_an_external_exit(setup):
    w, cfg, broker, make, day, tmp = setup
    day(1)
    broker.st["positions"]["A"] = 0.0           # broker-side stop fired overnight
    broker.st["cash"] += 50 * 100.0
    broker._save()
    w.i = 2
    broker.clock = dt.datetime.combine(w.days[2].date(), dt.time(15, 20))
    t = make()
    res = t.pre_close()
    assert any(e.kind == "external_exit" and e.asset == "A" for e in t.risk.events)
    assert all(o["symbol"] != "A" or o["side"] != "buy" for o in res.get("orders", []))


def test_split_is_reconciled_and_mismatch_aborts(setup):
    w, cfg, broker, make, day, tmp = setup
    day(1)
    w.i = 2                                     # 2-for-1 split of B (held 80): the simulator applies it
    broker.clock = dt.datetime.combine(w.days[2].date(), dt.time(15, 20))
    res = _trader(cfg, broker, w.target, split_fn=lambda syms, d: {"B": 2.0}).pre_close(dry_run=True)
    assert res["status"] == "dry_run"
    b = [o for o in res["orders"] if o["symbol"] == "B"]
    assert broker.positions()["B"] == 160 and not b   # frozen today: no live price to size it
    broker.st["positions"]["B"] = 95.0          # unexplained change
    broker._save()
    res = _trader(cfg, broker, w.target, split_fn=lambda syms, d: {}).pre_close(dry_run=True)
    assert "position mismatch" in res["reason"]


def test_cancel_is_scoped_to_the_account(tmp_path):
    b = SimBroker(tmp_path / "s.json")
    b.st["orders"] = [{"id": "1", "symbol": "A", "side": "buy", "qty": 1, "status": "open", "tag": "mine-1"},
                      {"id": "2", "symbol": "B", "side": "buy", "qty": 1, "status": "open", "tag": "manual"}]
    assert b.cancel_all(prefix="mine") == 1 and len(b.open_orders()) == 1


def test_trader_never_cancels_an_account_with_a_longer_name(setup):
    """Account 't' must not cancel orders of account 't2' (shared prefix)."""
    w, cfg, broker, make, day, tmp = setup
    broker.st["orders"] = [{"id": "x", "symbol": "B", "side": "buy", "qty": 1, "status": "open",
                            "tag": "t2-c0304-120000", "tif": "cls"}]
    broker._save()
    w.i = 1
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(15, 20))
    assert make().pre_close()["status"] == "submitted"
    assert any(o["tag"] == "t2-c0304-120000" for o in broker.open_orders())


def test_alpaca_symbol_mapping():
    assert AlpacaBroker._to_alpaca("BRK-B") == "BRK.B" and AlpacaBroker._from_alpaca("BF.B") == "BF-B"


def test_state_writes_are_atomic(tmp_path):
    """The simulator's state goes through the atomic writer: the file is complete
    and no temp file is left behind."""
    from trading.core.storage import atomic_write_text
    atomic_write_text(tmp_path / "a" / "x.json", '{"k": 1}')
    assert (tmp_path / "a" / "x.json").read_text() == '{"k": 1}'
    b = SimBroker(tmp_path / "s" / "sim.json", starting_cash=123.0)
    b._save()
    assert SimBroker(tmp_path / "s" / "sim.json").account().cash == 123.0
    assert [p.name for p in (tmp_path / "s").iterdir()] == ["sim.json"]


# ── close orders: MOC or plain market (Alpaca paper does not fill MOC reliably) ──
def test_close_order_config_is_validated():
    with pytest.raises(ValueError):
        TradingConfig.from_dict({"orders": {"close_order": "limit"}}).validate()
    with pytest.raises(ValueError):            # the simulator only fills at the close
        TradingConfig.from_dict({"broker": {"name": "sim"}, "orders": {"close_order": "market"}}).validate()
    TradingConfig.from_dict({"broker": {"name": "alpaca"}, "orders": {"close_order": "market"}}).validate()
    assert OrderConfig().close_order == "moc"


def test_every_alpaca_account_trades_with_market_orders():
    root = Path(__file__).parent.parent / "trading/deploy"
    for f in sorted((root / "accounts").glob("*.yaml")) + [root / "production.yaml"]:
        cfg = TradingConfig.load(f)
        if cfg.broker.name == "alpaca":
            assert cfg.orders.close_order == "market", f.name


class _RecordingBroker(SimBroker):
    """The simulator, recording the time in force; 'day' orders settle like MOC
    (only for testing the trader's wiring) and unfilled orders can be injected."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tifs, self.unfilled = [], []

    def submit(self, orders, tag, tif="cls"):
        self.tifs.append(tif)
        return super().submit(orders, tag, tif="cls" if tif == "day" else tif)

    def unfilled_today(self, account):
        return self.unfilled


def _trader_with(tmp_path, close_order):
    w = World()
    cfg = TradingConfig.from_dict({
        "account_name": "t", "state_dir": str(tmp_path / "state"),
        "broker": {"name": "sim"}, "capital": {"fraction": 1.0, "max_capital": 10000},
        "orders": {"close_order": close_order},
        "risk": {"stop_loss": None, "max_position_weight": 0.6, "daily_loss_limit": None,
                 "portfolio_drawdown_limit": None, "catastrophic_stop": None},
        "checks": {"kill_switch_file": str(tmp_path / "KILL")},
    })
    broker = _RecordingBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)
    alerts = []
    w.i = 1
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(15, 20))
    return w, broker, alerts, (lambda: Trader(cfg, broker, w.target, alert_fn=alerts.append))


@pytest.mark.parametrize("close_order,tif", [("moc", "cls"), ("market", "day")])
def test_pre_close_sends_the_configured_order_type(tmp_path, close_order, tif):
    w, broker, alerts, make = _trader_with(tmp_path, close_order)
    assert make().pre_close()["status"] == "submitted"
    assert broker.tifs == [tif]


def test_post_close_alerts_on_unfilled_orders(tmp_path):
    w, broker, alerts, make = _trader_with(tmp_path, "market")
    make().pre_close()
    broker.settle(w.px.loc[w.days[1]])
    broker.unfilled = [{"symbol": "A", "status": "expired", "qty": 50.0, "filled_qty": 0.0}]
    broker.clock = dt.datetime.combine(w.days[1].date(), dt.time(16, 30))
    assert make().post_close(closes=w.px.loc[w.days[1]])["status"] == "done"
    assert any("did not fill" in a and "A expired (0/50)" in a for a in alerts)


def test_alpaca_unfilled_orders_filter():
    from types import SimpleNamespace as O

    from trading.live.alpaca_broker import unfilled_orders

    def order(cid, status, sym="BRK.B", qty="5", filled="0"):
        return O(client_order_id=cid, status=O(value=status), symbol=sym, qty=qty, filled_qty=filled)
    got = unfilled_orders([order("acct-c1216-1", "expired"),
                           order("acct-c1216-2", "filled", filled="5"),
                           order("acct-c1216-3", "canceled"),
                           order("acct-stop-1216", "expired"),
                           order("acct2-c1216-1", "rejected"),
                           order("acct-c1216-4", "rejected", sym="MSI", qty="2", filled="1")], "acct")
    assert got == [{"symbol": "BRK-B", "status": "expired", "qty": 5.0, "filled_qty": 0.0},
                   {"symbol": "MSI", "status": "rejected", "qty": 2.0, "filled_qty": 1.0}]
