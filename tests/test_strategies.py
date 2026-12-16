"""Tests for the v3 strategy research stack, all on synthetic data (no network).

The most important test is ``test_no_lookahead``: for every registered
strategy, targets computed on a panel truncated at date T must equal the
targets computed on the full panel up to T. A strategy that peeks at future
prices fails it.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.panel import PricePanel  # noqa: E402
from evaluation import performance as perf  # noqa: E402
from evaluation.metrics import compute_metrics, max_drawdown, sharpe_ratio  # noqa: E402
from strategy.engine import EngineConfig, run_backtest  # noqa: E402
from strategy.library import get_strategy, list_strategies  # noqa: E402
from strategy.library.base import quantile_weights, rebalance_mask  # noqa: E402


def make_panel(n_days=700, n_stocks=60, seed=0) -> PricePanel:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, n_days)
    beta = rng.uniform(0.5, 1.5, n_stocks)
    rets = mkt[:, None] * beta[None, :] + rng.normal(0, 0.015, (n_days, n_stocks))
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    close = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=cols)
    close["SPY"] = 100 * np.cumprod(1 + mkt)
    opn = close.shift(1).fillna(close) * (1 + rng.normal(0, 0.002, close.shape))
    vol = pd.DataFrame(rng.uniform(1e6, 5e6, close.shape), index=idx, columns=close.columns)
    member = pd.DataFrame(True, index=idx, columns=close.columns)
    member["SPY"] = False
    member.loc[: idx[300], "S05"] = False  # joins the index late
    sectors = {c: ["Tech", "Health", "Energy"][i % 3] for i, c in enumerate(cols)}
    sectors["SPY"] = "Index"
    return PricePanel(open=opn, high=close * 1.01, low=close * 0.99, close=close, volume=vol,
                      membership=member, sectors=sectors,
                      rf_daily=pd.Series(0.02 / 252, index=idx), name="synthetic")


@pytest.fixture(scope="module")
def panel():
    return make_panel()


def _inputs(name, panel):
    """Offline stand-ins for provider inputs, supplied by each strategy."""
    return {"execution_lag": 1, **get_strategy(name).example_inputs(panel)}


SMALL = {"pca_stat_arb": {"n_factors": 3, "pca_window": 120, "resid_window": 40},
         "momentum": {"lookback": 120, "skip": 10}, "residual_momentum": {"lookback": 120, "beta_window": 120},
         "managed_momentum": {"lookback": 120, "vol_window": 60}, "sector_trend": {"lookback": 120},
         "sector_momentum": {"lookback": 120},
         "seasonality": {"min_years": 1}, "seasonality_ls": {"min_years": 1},
         "corr_timing": {"min_history": 120},
         "vrp_timing": {"min_history": 120},
         "momentum_state": {"state_window": 120},
         "long_term_reversal": {"lookback": 300, "skip": 60},
         "bab": {"corr_window": 250, "corr_min": 200, "vol_window": 120, "vol_min": 110},
         "combo": {"component_params": {"corr_timing": {"min_history": 120}}}}


# ── strategies ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", list(list_strategies()))
def test_strategy_runs_and_is_bounded(name, panel):
    strat = get_strategy(name)(**SMALL.get(name, {}))
    sig = strat.generate(panel, _inputs(name, panel))
    t = sig.targets
    assert t.shape == panel.close.shape
    rows = t.dropna(how="all")
    assert len(rows) > 0, "strategy never trades"
    # 200% unless the strategy declares a pre-registered higher bound (bab: beta-neutral legs)
    bound = getattr(type(strat), "max_gross", 2.0)
    assert (rows.abs().sum(axis=1) <= bound + 1e-9).all(), f"gross exposure above {bound:.0%}"
    # never holds a stock before it joined the universe (except hedges in SPY)
    early = rows.loc[: panel.close.index[300], "S05"].fillna(0)
    assert (early.abs() < 1e-12).all()


@pytest.mark.parametrize("name", list(list_strategies()))
def test_no_lookahead(name, panel):
    """Targets up to T must not change when data after T is removed."""
    params = SMALL.get(name, {})
    cut = panel.close.index[520]
    full = get_strategy(name)(**params).generate(panel, _inputs(name, panel)).targets
    short_panel = panel.slice(None, cut)
    short = get_strategy(name)(**params).generate(short_panel, _inputs(name, short_panel)).targets
    a = full.loc[:cut].fillna(-99.0)
    b = short.loc[:cut].fillna(-99.0)
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-10, obj=f"{name} targets")


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        get_strategy("momentum")(not_a_param=1)


def test_quantile_weights_long_short_is_dollar_neutral():
    idx = pd.bdate_range("2020-01-01", periods=3)
    scores = pd.DataFrame(np.arange(60, dtype=float).reshape(3, 20), index=idx)
    w = quantile_weights(scores, scores.notna(), quantile=0.2, long_short=True, min_names=1)
    assert np.allclose(w.sum(axis=1), 0)
    assert np.allclose(w.abs().sum(axis=1), 1)
    assert (w.iloc[:, -4:] > 0).all().all() and (w.iloc[:, :4] < 0).all().all()


# ── engine ───────────────────────────────────────────────────────────────────

def _two_asset(n=10, r=0.01):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rets = pd.DataFrame({"A": r, "B": 0.0}, index=idx)
    return idx, rets


def test_engine_execution_lag_and_returns():
    idx, rets = _two_asset()
    tg = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    tg.iloc[0] = [1.0, 0.0]
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=0, execution_lag=1))
    # decided day 0, traded at close of day 1, earns from day 2
    assert out.returns.iloc[0] == 0 and out.returns.iloc[1] == 0
    assert math.isclose(out.returns.iloc[2], 0.01)
    out0 = run_backtest(tg, rets, None, EngineConfig(cost_bps=0, execution_lag=0))
    assert math.isclose(out0.returns.iloc[1], 0.01)


def test_engine_costs_proportional_to_turnover():
    idx, rets = _two_asset(r=0.0)
    tg = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    tg.iloc[0] = [1.0, 0.0]
    tg.iloc[3] = [-1.0, 0.0]   # flip: trades 2 units
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=10, borrow_bps=0, execution_lag=0))
    assert math.isclose(out.turnover.iloc[0], 1.0)
    assert math.isclose(out.turnover.iloc[3], 2.0)
    assert math.isclose(out.costs.iloc[3], 2.0 * 10 / 1e4)


def test_engine_cash_earns_risk_free_and_leverage_pays():
    idx, rets = _two_asset(r=0.0)
    rf = pd.Series(0.0001, index=idx)
    tg = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    tg.iloc[0] = [0.5, 0.0]
    out = run_backtest(tg, rets, rf, EngineConfig(cost_bps=0, execution_lag=0))
    assert math.isclose(out.returns.iloc[2], 0.5 * 0.0001, rel_tol=1e-3)  # drift moves cash share slightly
    tg.iloc[0] = [2.0, 0.0]
    out = run_backtest(tg, rets, rf, EngineConfig(cost_bps=0, execution_lag=0, financing_spread_bps=252))
    assert math.isclose(out.returns.iloc[2], -1.0 * (0.0001 + 0.0001), rel_tol=1e-3)


def test_engine_weights_drift_between_rebalances():
    idx = pd.bdate_range("2020-01-01", periods=5)
    rets = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0, 0.0], "B": 0.0}, index=idx)
    tg = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    tg.iloc[0] = [0.5, 0.5]
    tg.iloc[3] = [0.5, 0.5]
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=0, execution_lag=0))
    # after +10% on A, the book is 0.55/0.45 of 1.05 -> rebalancing trades |0.5-0.5238|*2
    assert math.isclose(out.turnover.iloc[3], 2 * (0.55 / 1.05 - 0.5), rel_tol=1e-9)


def test_overnight_session_round_trips_daily():
    idx, rets = _two_asset(r=0.001)
    tg = pd.DataFrame({"A": 1.0, "B": 0.0}, index=idx)
    out = run_backtest(tg, rets, None, EngineConfig(cost_bps=1, borrow_bps=0, execution_lag=1), session="co")
    assert math.isclose(out.turnover.iloc[5], 2.0)
    assert math.isclose(out.returns.iloc[5], 0.001 - 2 * 1e-4)


# ── statistics ───────────────────────────────────────────────────────────────

def test_psr_and_dsr_behave():
    rng = np.random.default_rng(3)
    good = pd.Series(rng.normal(0.001, 0.01, 2500))
    noise = pd.Series(rng.normal(0.0, 0.01, 2500))
    assert perf.probabilistic_sharpe_ratio(good) > 0.99
    assert 0.0 < perf.probabilistic_sharpe_ratio(noise) < 0.99
    trials = rng.normal(0, 0.02, 200)
    # more trials -> higher bar -> lower DSR
    assert perf.deflated_sharpe_ratio(good, trials, 200) < perf.probabilistic_sharpe_ratio(good)
    assert perf.expected_max_sharpe(1000, 0.0004) > perf.expected_max_sharpe(10, 0.0004)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0005, 0.01, 2000))
    lo, hi = perf.stationary_bootstrap_sharpe_ci(r, n_boot=400)
    assert lo < perf.sharpe(r) < hi


def test_drawdown_and_cagr():
    r = pd.Series([0.10, -0.50, 0.20])
    assert math.isclose(perf.max_drawdown(r), -0.5)
    assert math.isclose(perf.cagr(pd.Series([0.01] * 252)), 1.01 ** 252 - 1)


# ── the h=21 overlap bug (regression) ────────────────────────────────────────

def test_overlapping_horizon_metrics_not_inflated():
    """With h-day overlapping targets, metrics must use non-overlapping data.

    Build a daily random walk, form 21-day forward returns, and a signal
    with no skill. Treating overlapping rows as daily inflates Sharpe by
    ~sqrt(21) and compounds each move ~21 times (the old 'Sharpe 1.51,
    drawdown -99.99%' bug)."""
    rng = np.random.default_rng(7)
    daily = rng.normal(0.0008, 0.012, 3000)  # true Sharpe ~1
    price = np.cumprod(1 + daily)
    h = 21
    fwd = price[h:] / price[:-h] - 1
    signal = np.ones_like(fwd)  # always long: Sharpe should be ~buy-and-hold
    true_sr = daily.mean() / daily.std() * np.sqrt(252)
    fixed = sharpe_ratio(fwd, signal, horizon=h)
    broken = sharpe_ratio(fwd, signal, horizon=1)
    assert abs(fixed - true_sr) < 0.5
    assert broken > 2.5 * fixed
    assert max_drawdown(fwd, signal, horizon=1) < max_drawdown(fwd, signal, horizon=h)
    m = compute_metrics(fwd, signal, ["sharpe", "max_drawdown"], horizon=h)
    assert math.isclose(m["sharpe"], fixed)
