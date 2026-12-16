"""Pre-open (market-on-open) phase, intraday target timestamps, and the hard
decommission ("retire") rule."""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from trading.core.config import TradingConfig  # noqa: E402
from trading.deploy.notify import digest, format_post_close, format_pre_close  # noqa: E402
from trading.live.sim_broker import SimBroker  # noqa: E402
from trading.live.trader import TargetSnapshot, Trader  # noqa: E402

DAYS = list(pd.bdate_range("2024-03-04", periods=6))
CLOSES = pd.DataFrame({"A": [100, 100, 100, 100, 100, 100], "B": [50] * 6}, index=DAYS, dtype=float)
OPENS = pd.DataFrame({"A": [101] * 6, "B": [51] * 6}, index=DAYS, dtype=float)


def at(i, h, m=0):
    return dt.datetime.combine(DAYS[i].date(), dt.time(h, m))


def make_cfg(tmp, **extra):
    d = {"account_name": "t", "state_dir": str(tmp / "state"),
         "broker": {"name": "sim", "sim_state_file": str(tmp / "sim.json"), "sim_starting_cash": 10000.0},
         "capital": {"fraction": 1.0, "max_capital": 10000},
         "orders": {"max_order_notional": 20000},
         "risk": {"stop_loss": None, "max_position_weight": 0.6, "daily_loss_limit": None,
                  "portfolio_drawdown_limit": None, "catastrophic_stop": None},
         "checks": {"kill_switch_file": str(tmp / "KILL")},
         "schedule": {"phases": ["pre_open", "pre_close", "post_close"]}}
    d.update(extra)
    cfg = TradingConfig.from_dict(d)
    cfg.validate()
    return cfg


class Strategy:
    """Target decided at a given timestamp with data through the previous close."""
    def __init__(self, weights=None, decided=None):
        self.weights = weights or {"A": 0.5, "B": 0.4}
        self.decided = decided
        self.i = 1

    def __call__(self):
        prev = DAYS[self.i - 1]
        return TargetSnapshot(pd.Series(self.weights), self.decided or prev, prev, CLOSES.loc[prev])


@pytest.fixture
def env(tmp_path):
    cfg = make_cfg(tmp_path)
    broker = SimBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)
    strat = Strategy()

    def trader(c=None):
        t = Trader(c or cfg, broker, strat)
        t.opens_fn = lambda: OPENS.loc[DAYS[strat.i]]
        return t
    return cfg, broker, strat, trader, tmp_path


def test_pre_open_fills_at_the_open_then_close_holds(env):
    cfg, broker, strat, trader, _ = env
    broker.clock = at(1, 9, 10)
    res = trader().pre_open()
    assert res["status"] == "submitted" and res["phase"] == "pre-open"
    assert all(o["tif"] == "opg" for o in broker.st["orders"])
    assert broker.positions() == {}                              # not filled before the open
    broker.clock = at(1, 15, 20)
    res = trader().pre_close()                                   # fills the open orders first
    assert res["status"] == "hold"                               # same target: not traded twice
    assert broker.positions() == {"A": 50, "B": 80}
    assert {o["symbol"]: o["fill_price"] for o in broker.st["orders"]} == {"A": 101.0, "B": 51.0}
    broker.clock = at(1, 16, 30)
    post = trader().post_close(closes=CLOSES.loc[DAYS[1]])
    assert post["status"] == "done"
    assert trader().state["positions_before"] == {"A": 50, "B": 80}   # set at end of day


def test_open_fills_reconcile_at_close_and_start_of_day_positions_kept(env):
    cfg, broker, strat, trader, _ = env
    broker.clock = at(1, 15, 20)                                 # day 1: a normal close trade
    trader().pre_close()
    broker.settle(CLOSES.loc[DAYS[1]])
    broker.clock = at(1, 16, 30)
    trader().post_close(closes=CLOSES.loc[DAYS[1]])
    start = dict(broker.positions())
    strat.i, strat.weights = 2, {"A": 0.2, "B": 0.4}             # day 2: sell A at the open
    broker.clock = at(2, 9, 10)
    t = Trader(cfg, broker, strat)                               # no opens_fn: a real broker fills itself
    assert t.pre_open()["status"] == "submitted"
    sell = next(o for o in broker.st["orders"] if o["status"] == "open")
    broker.st["orders"][broker.st["orders"].index(sell)]["status"] = "filled"
    broker.st["positions"]["A"] = start["A"] - sell["qty"] / 2  # half filled
    broker.st["cash"] += sell["qty"] / 2 * 101
    broker._save()
    broker.clock = at(2, 15, 20)
    res = Trader(cfg, broker, strat).pre_close()
    assert res["status"] == "hold"                               # partial open fill is not a mismatch
    assert Trader(cfg, broker, strat).state["positions_before"] == start
    broker.st["positions"]["B"] = 7.0                            # an unexplained change still aborts
    broker._save()
    st = Trader(cfg, broker, strat)
    st.state["last_pre_close"] = None
    assert "position mismatch for B" in st.pre_close()["reason"]


def test_intraday_target_timestamps(env):
    cfg, broker, strat, trader, _ = env
    strat.decided = at(1, 6, 5)                                  # morning research brief
    broker.clock = at(1, 9, 10)
    assert trader().pre_open()["status"] == "submitted"
    broker.clock = at(1, 15, 20)
    assert trader().pre_close()["status"] == "hold"              # 06:05 target already traded
    t = trader()
    t.state["last_pre_close"] = None
    strat.decided, strat.weights = at(1, 14, 40), {"A": 0.1, "B": 0.4}   # afternoon update
    res = t.pre_close()
    assert res["status"] == "submitted" and res["rebalance"] and res["phase"] == "pre-close"
    assert trader().state["last_traded_target_date"] == str(pd.Timestamp(at(1, 14, 40)))


def test_daily_strategy_unchanged_and_phase_windows(env, tmp_path):
    cfg, broker, strat, trader, _ = env
    from trading.deploy.main import _due_phase
    daily = make_cfg(tmp_path, schedule={"phases": ["pre_close", "post_close"]})
    broker.clock = at(1, 9, 10)
    assert _due_phase(trader(daily)) is None                     # pre-open not configured
    assert _due_phase(trader()) == "pre-open"
    broker.clock = at(1, 8, 0)
    assert "too early" in trader().pre_open()["reason"]
    broker.clock = at(1, 9, 29)
    assert "too late for MOO" in trader().pre_open()["reason"]
    broker.clock = at(1, 9, 10)
    trader().pre_open()
    assert _due_phase(trader()) is None                          # ran today
    broker.clock = at(1, 15, 20)
    assert _due_phase(trader(daily)) == "pre-close"
    assert trader(daily).pre_close()["status"] == "hold"         # daily target: same day-0 decision
    broker.clock = at(1, 16, 30)
    assert _due_phase(trader(daily)) == "post-close"


def test_config_validation():
    with pytest.raises(ValueError):
        make_cfg(Path("/tmp"), schedule={"phases": ["pre_lunch"]})
    with pytest.raises(ValueError):
        make_cfg(Path("/tmp"), retire={"max_loss": 1.5})
    with pytest.raises(ValueError):
        TradingConfig.from_dict({"retire": {"max_los": 0.1}})


def _close_day(trader, broker, strat, i, closes):
    strat.i = i
    broker.clock = at(i, 15, 20)
    pre = trader().pre_close()
    broker.settle(closes)
    broker.clock = at(i, 16, 30)
    post = trader().post_close(closes=closes)
    return pre, post


def test_retire_on_max_loss_liquidates_and_stays_retired(tmp_path):
    cfg = make_cfg(tmp_path, retire={"max_loss": 0.10}, schedule={"phases": ["pre_close", "post_close"]})
    broker = SimBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)
    strat = Strategy({"A": 0.6})

    def trader():
        return Trader(cfg, broker, strat)
    _close_day(trader, broker, strat, 1, pd.Series({"A": 100.0, "B": 50.0}))
    strat.decided = DAYS[1]
    _, post = _close_day(trader, broker, strat, 2, pd.Series({"A": 85.0, "B": 50.0}))
    assert "retired" not in post                                 # 60 sh: -15% on A = -9% sleeve
    strat.decided = DAYS[1]
    _, post = _close_day(trader, broker, strat, 3, pd.Series({"A": 80.0, "B": 50.0}))
    assert post["retired"]["reason"].startswith("loss")          # -20% on A = -12% sleeve
    assert "RETIRED" in format_post_close("t", post, 9000.0)
    strat.decided = DAYS[3]                                      # strategy wants to buy more
    pre, _ = _close_day(trader, broker, strat, 4, pd.Series({"A": 80.0, "B": 50.0}))
    assert pre["status"] == "submitted" and [o["side"] for o in pre["orders"]] == ["sell"]
    assert broker.positions() == {}
    strat.decided = DAYS[4]
    pre, _ = _close_day(trader, broker, strat, 5, pd.Series({"A": 80.0, "B": 50.0}))
    assert pre["status"] == "skipped" and "retired" in pre["reason"]
    t = trader()
    assert t.retired()
    t.unretire(t.capital(broker.account().equity))
    t2 = trader()
    assert not t2.retired() and t2.state["start_capital"] == pytest.approx(t2.state["peak_capital"])


def test_retire_on_max_drawdown(tmp_path):
    cfg = make_cfg(tmp_path, retire={"max_loss": 0.5, "max_drawdown": 0.10},
                   schedule={"phases": ["pre_close", "post_close"]})
    broker = SimBroker(tmp_path / "sim.json", starting_cash=10000.0, cost_bps=0)
    strat = Strategy({"A": 0.6})

    def trader():
        return Trader(cfg, broker, strat)
    _close_day(trader, broker, strat, 1, pd.Series({"A": 100.0}))
    strat.decided = DAYS[1]
    _close_day(trader, broker, strat, 2, pd.Series({"A": 130.0}))   # new peak (+18%)
    _, post = _close_day(trader, broker, strat, 3, pd.Series({"A": 105.0}))
    assert post["retired"]["reason"].startswith("drawdown")      # +3% from start, -12.7% from peak


def test_retire_cli_off(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from trading.deploy import main
    cfg = make_cfg(tmp_path, retire={"max_loss": 0.1})
    path = tmp_path / "acct.yaml"
    d = cfg.to_dict()
    d["risk"] = {k: v for k, v in d["risk"].items()}
    path.write_text(yaml.safe_dump(d))
    t = Trader(cfg, SimBroker(tmp_path / "sim.json", 10000.0), lambda: None)
    t.state["retired"] = {"date": "2024-03-05", "reason": "loss 12%", "capital": 8800.0}
    t._save()
    r = CliRunner().invoke(main.cli, ["retire", "status", "--config", str(path)])
    assert "RETIRED" in r.output, r.output
    r = CliRunner().invoke(main.cli, ["retire", "off", "--config", str(path)])
    assert "un-retired" in r.output, r.output
    assert not Trader(cfg, SimBroker(tmp_path / "sim.json", 10000.0), lambda: None).retired()


def test_notify_open_phase_formatting():
    res = {"status": "submitted", "phase": "pre-open", "capital": 50000, "live_money": False,
           "orders": [{"symbol": "AAA", "side": "buy", "qty": 1, "notional": 100.0}],
           "results": [], "target": {"AAA": 0.1}}
    msg = format_pre_close("acct", res)
    assert "1 MOO orders" in msg
    assert digest("pre-open", [msg], dt.date(2026, 12, 17)).startswith("🔔 Orders for today's open")
    assert "MOC" in format_pre_close("acct", {**res, "phase": "pre-close"})
