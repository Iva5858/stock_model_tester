"""Tests for the shared risk overlay (trading/core/risk.py) and its engine hook."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy.engine import EngineConfig, run_backtest  # noqa: E402
from trading.core.risk import RiskLimits, RiskManager  # noqa: E402


def _path(prices_a, prices_b=None):
    idx = pd.bdate_range("2021-01-04", periods=len(prices_a))
    px = pd.DataFrame({"A": prices_a, "B": prices_b if prices_b is not None else [100.0] * len(prices_a)},
                      index=idx)
    return px, px.pct_change().fillna(0.0)


def _hold_a(px, weight=0.5):
    tg = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    tg.iloc[0] = [weight, 0.0]
    return tg


def test_stop_loss_exits_after_lag_and_blocks_reentry():
    a = [100, 100, 95, 88, 80, 78, 90, 100, 110, 120]
    px, rets = _path(a)
    tg = _hold_a(px)
    tg.iloc[5] = [0.5, 0.0]   # strategy tries to re-buy during cooldown
    rm = RiskManager(RiskLimits(stop_loss=0.15, stop_cooldown=10, portfolio_drawdown_limit=None,
                                daily_loss_limit=None, max_position_weight=1.0))
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=0, execution_lag=1), risk=rm, prices=px)
    ev = rm.events_frame()
    assert list(ev["kind"]) == ["stop_loss"] and ev.iloc[0]["asset"] == "A"
    # bought at close of bar 1 (lag 1) at 100; close 80 on bar 4 <= 85 -> exit at close of bar 5
    assert ev.iloc[0]["date"] == str(px.index[4].date())
    assert out.gross_exposure.iloc[5] > 0 and out.gross_exposure.iloc[6] == 0
    assert (out.gross_exposure.iloc[6:] == 0).all(), "re-entered during cooldown"


def test_short_stop_and_trailing_stop():
    rm = RiskManager(RiskLimits(stop_loss=0.10, trailing_stop=0.05, portfolio_drawdown_limit=None,
                                daily_loss_limit=None, max_position_weight=1.0))
    names = pd.Index(["S", "L"])
    rm.on_close("2021-01-04", pd.Series([100.0, 100.0], names), pd.Series([0.0, 0.0], names), 1.0)
    rm.on_fill(pd.Series([100.0, 100.0], names), pd.Series([0.0, 0.0], names), pd.Series([-0.3, 0.3], names))
    # short rises 11% -> stop; long rises to 120 then falls 6% -> trailing stop
    rm.on_close("2021-01-05", pd.Series([103.0, 120.0], names), pd.Series([-0.3, 0.3], names), 1.0)
    act = rm.on_close("2021-01-06", pd.Series([111.0, 112.0], names), pd.Series([-0.3, 0.3], names), 1.0)
    assert set(act["exit"]) == {"S", "L"}
    kinds = dict(zip(rm.events_frame()["asset"], rm.events_frame()["kind"]))
    assert kinds == {"S": "stop_loss", "L": "trailing_stop"}


def test_circuit_breaker_liquidates_then_resumes():
    a = [100, 100, 90, 80, 70, 70, 70, 70, 70, 70, 70, 70]
    px, rets = _path(a)
    tg = _hold_a(px, weight=1.0)
    tg.iloc[8] = [1.0, 0.0]   # strategy wants back in after cooldown
    rm = RiskManager(RiskLimits(stop_loss=None, portfolio_drawdown_limit=0.15, breaker_cooldown=3,
                                daily_loss_limit=None, max_position_weight=1.0))
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=0, execution_lag=1), risk=rm, prices=px)
    kinds = list(rm.events_frame()["kind"])
    assert kinds[0] == "circuit_breaker" and "breaker_reset" in kinds
    assert out.gross_exposure.iloc[5] == 0           # flat after the breaker
    assert out.gross_exposure.iloc[-1] > 0.9         # back in after the reset


def test_caps_scale_targets():
    rm = RiskManager(RiskLimits(max_position_weight=0.2, max_gross_exposure=1.0, max_net_exposure=0.5))
    rm.on_close("2021-01-04", pd.Series(dtype=float), pd.Series(dtype=float), 1.0)
    t = rm.filter_target("2021-01-04", pd.Series({"A": 0.5, "B": 0.3, "C": -0.1, "SPY": 0.4}),
                         pd.Series(dtype=float))
    assert t["A"] <= 0.2 + 1e-12 and t.abs().sum() <= 1.0 + 1e-12 and abs(t.sum()) <= 0.5 + 1e-12
    assert t["SPY"] > 0.2   # exempt from the per-name cap


def test_daily_loss_halt_blocks_increases_only():
    rm = RiskManager(RiskLimits(daily_loss_limit=0.05, portfolio_drawdown_limit=None, max_position_weight=1.0))
    rm.on_close("2021-01-04", pd.Series(dtype=float), pd.Series(dtype=float), 1.0)
    rm.on_close("2021-01-05", pd.Series(dtype=float), pd.Series(dtype=float), 0.93)
    rm.on_close("2021-01-06", pd.Series(dtype=float), pd.Series(dtype=float), 0.93)
    cur = pd.Series({"A": 0.3, "B": 0.3})
    t = rm.filter_target("2021-01-06", pd.Series({"A": 0.6, "B": 0.1}), cur)
    assert t["A"] == pytest.approx(0.3) and t["B"] == pytest.approx(0.1)


def test_state_round_trips_for_live_persistence():
    rm = RiskManager(RiskLimits(stop_loss=0.2))
    rm.on_close("2021-01-04", pd.Series({"A": 50.0}), pd.Series({"A": 0.0}), 1.0)
    rm.on_fill(pd.Series({"A": 50.0}), pd.Series({"A": 0.0}), pd.Series({"A": 0.4}))
    clone = RiskManager.from_dict(rm.to_dict())
    assert clone.state.positions == rm.state.positions and clone.limits == rm.limits


def test_disabled_overlay_matches_plain_engine():
    a = list(100 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.02, 60)))
    px, rets = _path(a)
    tg = _hold_a(px, 0.8)
    plain = run_backtest(tg, rets, None, EngineConfig(cost_bps=5))
    over = run_backtest(tg, rets, None, EngineConfig(cost_bps=5), risk=RiskManager(RiskLimits.disabled()),
                        prices=px)
    pd.testing.assert_series_equal(plain.returns, over.returns)


def test_unknown_limit_rejected():
    with pytest.raises(ValueError):
        RiskLimits.from_dict({"stop_los": 0.1})
