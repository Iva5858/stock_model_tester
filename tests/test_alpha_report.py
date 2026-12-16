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
