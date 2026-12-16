"""Rule-level tests for suite v6 macro timing (credit_timing, vrp_timing). Offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.macro import _parse_fred_csv  # noqa: E402
from experiments.provider_macro import align_lagged  # noqa: E402
from strategy.library import get_strategy  # noqa: E402
from strategy.library.macro_timing import (credit_exposure, realised_variance,  # noqa: E402
                                           variance_risk_premium)
from tests.test_strategies import make_panel  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    return make_panel(n_days=1000, n_stocks=25, seed=3)


def test_fred_csv_parses_missing_dot_as_nan():
    s = _parse_fred_csv("observation_date,X\n2020-01-02,3.5\n2020-01-03,.\n2020-01-06,3.7\n", "X")
    assert s.dtype == float and np.isnan(s.iloc[1]) and s.iloc[2] == 3.7
    assert isinstance(s.index, pd.DatetimeIndex)


def test_hy_lag_is_exactly_one_session():
    idx = pd.bdate_range("2020-01-06", periods=10)
    raw = pd.Series(np.arange(10, dtype=float), index=idx)
    out = align_lagged(raw, idx)
    assert np.isnan(out.iloc[0])
    np.testing.assert_array_equal(out.iloc[1:].to_numpy(), raw.iloc[:-1].to_numpy())


def test_hy_lag_skips_non_sessions_and_ffill_limit():
    sessions = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    # observation on a Saturday is usable at the next session (Monday)
    raw = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2020-01-03", "2020-01-04"]))
    out = align_lagged(raw, sessions)
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[1])
    assert out.loc["2020-01-06"] == 2.0  # Friday's and Saturday's values both land Monday; latest wins
    long_idx = pd.bdate_range("2020-01-01", periods=12)
    out2 = align_lagged(pd.Series([5.0], index=long_idx[:1]), long_idx, ffill_limit=5)
    assert out2.notna().sum() == 6  # landing session + 5 forward fills


def test_credit_exposure_switches_at_ma_crossing():
    hy = pd.Series([4.0] * 10 + [5.0] * 3 + [3.0] * 5)
    expo = credit_exposure(hy, ma_window=5, low_exposure=0.5)
    assert expo.iloc[:4].isna().all()
    assert (expo.iloc[4:10] == 1.0).all()      # equal to MA counts as <= MA
    assert expo.iloc[10] == 0.5                 # spread jumps above its MA
    assert expo.iloc[13] == 1.0                 # back below its MA


def test_credit_targets_only_on_change(panel):
    hy = pd.Series(np.r_[np.full(300, 4.0), np.full(300, 6.0), np.full(400, 3.0)], index=panel.close.index)
    sig = get_strategy("credit_timing")().generate(panel, {"credit_spread": hy})
    spy = sig.targets["SPY"].dropna()
    assert list(spy.values) == [1.0, 0.5, 1.0]
    assert spy.index[1] == panel.close.index[300]
    assert sig.targets.drop(columns="SPY").loc[spy.index].abs().sum().sum() == 0.0


def test_vrp_formula_on_toy_series():
    close = pd.Series(100 * np.exp(np.cumsum(np.r_[0.0, np.tile([0.01, -0.01], 15)])))
    rv = realised_variance(close, window=21)
    assert rv.iloc[:21].isna().all()
    assert rv.iloc[21] == pytest.approx(0.01 ** 2 * 21 * 252 / 21)
    vix = pd.Series(20.0, index=close.index)
    vrp = variance_risk_premium(vix, close)
    assert vrp.iloc[25] == pytest.approx(0.04 - 0.0252)


def test_vrp_rebalances_monthly_and_waits_for_history(panel):
    strat = get_strategy("vrp_timing")(min_history=300)
    t = strat.generate(panel, strat.example_inputs(panel)).targets["SPY"].dropna()
    assert len(t) > 0 and set(t.unique()) <= {0.5, 1.0}
    assert (t.index >= panel.close.index[300 + 21 - 1]).all()
    assert t.index.to_series().dt.to_period("M").is_unique


@pytest.mark.parametrize("name,params", [("credit_timing", {}), ("vrp_timing", {"min_history": 120})])
def test_no_lookahead_by_truncation(panel, name, params):
    cls = get_strategy(name)
    full = cls(**params).generate(panel, cls.example_inputs(panel)).targets
    for k in (400, 650, 900):
        cut = panel.close.index[k]
        sp = panel.slice(None, cut)
        short = cls(**params).generate(sp, cls.example_inputs(sp)).targets
        pd.testing.assert_frame_equal(full.loc[:cut].fillna(-99.0), short.loc[:cut].fillna(-99.0),
                                      check_exact=False, atol=1e-12)
    assert full["SPY"].notna().sum() > 0


def test_works_on_spy_only_panel(panel):
    sp = panel.slice(None, None)
    sp.close = sp.close[["SPY"]]
    cls = get_strategy("credit_timing")
    t = cls().generate(sp, cls.example_inputs(sp)).targets
    assert list(t.columns) == ["SPY"] and t["SPY"].notna().any()
