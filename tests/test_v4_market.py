"""Offline tests for the v4 calendar / volatility-regime strategies."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.events import parse_fomc_heading  # noqa: E402
from strategy.engine import EngineConfig, run_backtest  # noqa: E402
from strategy.library import get_strategy  # noqa: E402
from strategy.library.event_calendar import earn_days, month_start_plan  # noqa: E402
from strategy.library.vol_regime import panic_window  # noqa: E402
from tests.test_strategies import make_panel  # noqa: E402


def test_fomc_heading_parser():
    assert parse_fomc_heading("January 26-27 Meeting - 2010") == (pd.Timestamp("2010-01-27"), True)
    assert parse_fomc_heading("April/May 30-1 Meeting - 2019") == (pd.Timestamp("2019-05-01"), True)
    assert parse_fomc_heading("July 31-August 1  Meeting - 2012") == (pd.Timestamp("2012-08-01"), True)
    assert parse_fomc_heading("March 15 (unscheduled) Meeting - 2020")[1] is False
    assert parse_fomc_heading("May 9 Conference Call - 2010") is None


def test_month_plan_holds_exactly_the_month():
    idx = pd.bdate_range("2021-01-04", "2021-06-30")
    plan = month_start_plan(idx, lag=1)
    ed = earn_days(idx, 1)
    for t, m in plan.dropna().items():
        first = ed[idx.get_loc(t)]
        assert first.to_period("M") == m
        # the earn day is the month's first session
        assert first.day <= 4


def test_fomc_strategy_earns_only_on_meeting_days():
    panel = make_panel(n_days=400)
    idx = panel.close.index
    days = pd.DatetimeIndex([idx[50], idx[120], idx[200]])
    strat = get_strategy("fomc_drift")()
    sig = strat.generate(panel, {"execution_lag": 1, "fomc_days": days})
    rets = panel.returns("cc")
    out = run_backtest(sig.targets, rets, None, EngineConfig(cost_bps=0, execution_lag=1))
    held = out.gross_exposure[out.gross_exposure > 0.5].index
    assert set(held) == set(days)


def test_panic_window_length():
    panel = make_panel(n_days=600)
    close = panel.close["SPY"]
    crash = close.copy()
    crash.iloc[400:] *= 0.7
    panel.close["SPY"] = crash
    vix = pd.Series(20.0, index=close.index)
    vix.iloc[400] = 40.0
    win = panic_window(panel, vix, window=63)
    assert win.iloc[400] and win.iloc[462] and not win.iloc[463]
    assert not win.iloc[:400].any()
