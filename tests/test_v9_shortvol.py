"""v9 trial 196 ``short_volume``: FINRA loader, provider math and the book (offline)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import finra_short  # noqa: E402
from experiments.provider_short_volume import (abnormal_ratio, short_ratio_frame,  # noqa: E402
                                               short_volume, to_sessions)
from experiments.providers import get_signal_provider  # noqa: E402
from strategy.library import get_strategy  # noqa: E402
from tests.test_strategies import make_panel  # noqa: E402

NEW_FILE = """Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market
20240105|AAPL|1000|5|4000|N
20240105|BF/B|300|0|600|N
20240105|ZZZZ|1|0|2|N
"""
OLD_FILE = """Date|Symbol|ShortVolume|TotalVolume|Market
20100105|AAPL|2000|6000|Q
20100105|BRK.B|50|100|Q
20100105|BRK B|7|10|Q
3
"""


def test_normalize_symbol():
    assert finra_short.normalize_symbol("BRK.B") == "BRK-B"
    assert finra_short.normalize_symbol("BF/B") == "BF-B"
    assert finra_short.normalize_symbol(" brk b ") == "BRK-B"
    assert finra_short.normalize_symbol("AAPL") == "AAPL"


def test_parse_file_both_layouts_and_footer():
    new = finra_short.parse_file(NEW_FILE)
    assert list(new.columns) == finra_short.COLUMNS
    assert set(new["symbol"]) == {"AAPL", "BF-B", "ZZZZ"}
    assert new.loc[new.symbol == "AAPL", "total_volume"].item() == 4000
    old = finra_short.parse_file(OLD_FILE, symbols={"AAPL", "BRK-B"})
    assert len(old) == 3                                   # footer row "3" dropped
    assert (old["date"] == pd.Timestamp("2010-01-05")).all()
    assert finra_short.parse_file("").empty


def test_venue_summation():
    a = finra_short.parse_file(NEW_FILE)
    b = finra_short.parse_file(NEW_FILE.replace("|N\n", "|Q\n"))
    s = finra_short.combine_venues([a, b, None])
    row = s[s.symbol == "AAPL"].iloc[0]
    assert row["short_volume"] == 2000 and row["total_volume"] == 8000
    # BRK.B and "BRK B" in one file map to the same ticker and are summed too
    old = finra_short.combine_venues([finra_short.parse_file(OLD_FILE)])
    assert old.loc[old.symbol == "BRK-B", "short_volume"].item() == 57
    assert finra_short.combine_venues([]).empty


def _rows(ratios: pd.DataFrame, total: float = 1e6) -> pd.DataFrame:
    long = ratios.stack().rename("ratio").reset_index()
    long.columns = ["date", "symbol", "ratio"]
    return pd.DataFrame({"date": long["date"], "symbol": long["symbol"],
                         "short_volume": (long["ratio"] * total).round(),
                         "total_volume": total})


def test_short_ratio_ignores_low_volume_days():
    days = pd.bdate_range("2020-01-01", periods=2)
    rows = pd.DataFrame({"date": [days[0], days[0], days[1]], "symbol": ["A", "B", "A"],
                         "short_volume": [5_000, 4_000, 6_000],
                         "total_volume": [10_000, 9_999, 20_000]})
    r = short_ratio_frame(rows)
    assert r.loc[days[0], "A"] == pytest.approx(0.5)
    assert np.isnan(r.reindex(columns=["A", "B"]).loc[days[0], "B"])                   # < 10,000 shares ignored
    assert r.loc[days[1], "A"] == pytest.approx(0.3)


def test_abnormal_ratio_windows_and_min_obs():
    days = pd.bdate_range("2020-01-01", periods=70)
    x = pd.Series(np.arange(70, dtype=float) / 100, index=days)
    ratio = pd.DataFrame({"A": x, "B": x})
    ratio.iloc[:30, 1] = np.nan                            # B: only 33 valid of the last 63 at day 62
    ab = abnormal_ratio(ratio)
    d = 62
    exp = x.iloc[d - 4:d + 1].mean() - x.iloc[d - 62:d + 1].mean()
    assert ab["A"].iloc[d] == pytest.approx(exp)
    assert np.isnan(ab["A"].iloc[38])                      # 39 obs < 40
    assert not np.isnan(ab["A"].iloc[39])                  # 40 obs
    assert np.isnan(ab["B"].iloc[d])                       # 33 valid < 40
    assert not np.isnan(ab["B"].iloc[69])                  # 40 valid in days 7..69
    exp_b = x.iloc[65:70].mean() - x.iloc[30:70].mean()    # means over valid days only
    assert ab["B"].iloc[69] == pytest.approx(exp_b)


def test_to_sessions_uses_only_files_before_t():
    files = pd.bdate_range("2020-01-06", periods=5)        # Mon..Fri
    score = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=files)
    sessions = pd.bdate_range("2020-01-06", periods=6)
    s = to_sessions(score, sessions, ["A", "B"])
    assert np.isnan(s["A"].iloc[0])                        # Monday: no earlier file
    assert s["A"].iloc[1] == 1.0                           # Tuesday uses Monday's file
    assert s["A"].iloc[5] == 5.0                           # next Monday uses Friday's
    assert s["B"].isna().all()
    late = to_sessions(score, pd.DatetimeIndex(["2020-02-28"]), ["A"])
    assert np.isnan(late["A"].iloc[0])                     # stale beyond 10 days


def test_provider_point_in_time_and_registered():
    assert get_signal_provider("short_volume") is short_volume
    panel = make_panel(n_days=320, n_stocks=10)
    cols = [c for c in panel.close.columns if c != "SPY"]
    rng = np.random.default_rng(1)
    ratios = pd.DataFrame(rng.uniform(0.3, 0.6, (320, len(cols))), index=panel.close.index, columns=cols)
    full, diag = short_volume(panel, rows=_rows(ratios))
    t = panel.close.index[150]
    # changing the file for day t (and later) must not change the value at t
    ratios2 = ratios.copy()
    ratios2.loc[t:] = 0.99
    alt, _ = short_volume(panel, rows=_rows(ratios2))
    pd.testing.assert_series_equal(full.loc[t], alt.loc[t])
    assert full.loc[panel.close.index[151]].ne(alt.loc[panel.close.index[151]]).any()
    exp = ratios.iloc[145:150].mean() - ratios.iloc[87:150].mean()
    np.testing.assert_allclose(full.loc[t, cols].values, exp.values, atol=1e-6)
    assert "coverage_of_members_by_year" in diag and diag["file_days"] == 320


def test_book_is_weekly_decile_long_short():
    panel = make_panel()
    cols = [c for c in panel.close.columns if c != "SPY"]
    score = pd.DataFrame(np.tile(np.arange(len(cols), dtype=float), (len(panel.close), 1)),
                         index=panel.close.index, columns=cols)
    sig = get_strategy("short_volume")().generate(panel, {"short_volume": score})
    rows = sig.targets.dropna(how="all")
    assert len(rows) > 50
    assert (pd.Series(rows.index).dt.isocalendar().week.diff().fillna(1) != 0).all()  # one per week
    w = rows.iloc[-1]
    assert w.sum() == pytest.approx(0.0) and w.abs().sum() == pytest.approx(1.0)
    assert w.get("SPY", 0.0) == 0.0
    n_valid = len(cols)                                    # all 60 eligible late in the sample
    k = int(n_valid * 0.1)
    assert np.allclose(w[cols[:k]], 0.5 / k)        # lowest abnormal shorting: long
    assert np.allclose(w[cols[-k:]], -0.5 / k)      # highest: short
    assert (w[cols[k:-k]] == 0).all()


def test_parse_file_without_header():
    body = OLD_FILE.split("\n", 1)[1]
    df = finra_short.parse_file(body)
    assert len(df) == 3 and df.loc[df.symbol == "AAPL", "total_volume"].item() == 6000
    new_body = NEW_FILE.split("\n", 1)[1]
    assert finra_short.parse_file(new_body).loc[lambda d: d.symbol == "AAPL", "total_volume"].item() == 4000
