"""Rule-level checks for the v5 strategies (pre-registered semantics)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy.library.corr_timing import average_correlation  # noqa: E402
from strategy.library.event_premia import DividendIncrease, EarningsSeason  # noqa: E402


class P:
    """Minimal panel: always-eligible names A, B plus SPY."""
    def __init__(self, n=400):
        idx = pd.bdate_range("2010-01-04", periods=n)
        self.close = pd.DataFrame(100.0, index=idx, columns=["A", "B", "SPY"])
        self.membership = pd.DataFrame(True, index=idx, columns=self.close.columns)
        self.membership["SPY"] = False

    def returns(self, kind="cc"):
        return self.close.pct_change(fill_method=None)


def test_earnings_season_window():
    p = P()
    ear = pd.DataFrame(np.nan, index=p.close.index, columns=p.close.columns)
    known = 300                       # EAR known at session 300 -> d0 = 299 -> E = 362
    ear.iloc[known, 0] = 0.01
    sig = EarningsSeason().generate(p, {"earnings_ear": ear})
    held = sig.targets["A"].ffill().fillna(0) > 0
    on = np.flatnonzero(held.to_numpy())
    assert on[0] == 362 - 5 and on[-1] == 362 + 1          # decided E-5 .. E+1
    assert sig.targets["SPY"].ffill().iloc[on[0]] == pytest.approx(0.9)


def test_dividend_increase_events():
    p = P()
    idx = p.close.index
    amt = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    amt.iloc[[260, 323], 0] = [0.50, 0.56]      # +12% after ~3 months -> event at 323
    amt.iloc[[260, 323], 1] = [0.50, 0.53]      # +6% -> no event
    sig = DividendIncrease().generate(p, {"dividend_amounts": amt})
    a = sig.targets["A"].ffill().fillna(0) > 0
    assert np.flatnonzero(a.to_numpy())[0] == 323 and a.sum() == 60
    assert (sig.targets["B"].fillna(0) == 0).all()


def test_average_correlation_recovers_known_rho():
    rng = np.random.default_rng(0)
    n, k, rho = 3000, 40, 0.3
    common = rng.normal(size=(n, 1))
    r = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.normal(size=(n, k))
    df = pd.DataFrame(r * 0.01 * rng.uniform(0.5, 2.0, size=(1, k)))
    est = average_correlation(df, df.notna(), window=n)
    assert est.iloc[-1] == pytest.approx(rho, abs=0.05)
