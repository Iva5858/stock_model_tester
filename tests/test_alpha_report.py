"""Report helpers in evaluation/alpha_report.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.alpha_report import yearly_vs_benchmark  # noqa: E402


def test_yearly_vs_benchmark_compounds_each_year_and_skips_inactive_years():
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    bench = pd.Series(0.001, index=idx)
    strat = pd.Series(0.002, index=idx)
    strat[idx.year == 2020] = 0.0                      # not yet trading in 2020
    out = yearly_vs_benchmark({"SPY": bench, "s": strat}, "SPY")
    assert list(out.index) == ["s"]
    assert np.isnan(out.loc["s"].get(2020, np.nan))
    n21 = (idx.year == 2021).sum()
    assert np.isclose(out.loc["s", 2021], 1.002 ** n21 - 1.001 ** n21)


def test_recent_and_ex_crash_drops_the_crash_window_and_uses_the_last_years():
    from evaluation.alpha_report import recent_and_ex_crash
    idx = pd.bdate_range("2018-01-01", "2026-12-31")
    rng = np.random.default_rng(0)
    spy = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    strat = spy.copy()
    crash = (idx >= "2020-02-19") & (idx <= "2020-04-30")
    strat[crash] = -0.05                               # only the crash is bad
    out = recent_and_ex_crash({"SPY": spy, "s": strat}, "SPY", "2018-01-01")
    assert out.loc["s", "holdout"] < out.loc["s", "holdout_ex_crash"]
    assert np.isclose(out.loc["s", "holdout_ex_crash"], out.loc["SPY", "holdout_ex_crash"])
    assert np.isclose(out.loc["s", "last_3y"], out.loc["SPY", "last_3y"])
