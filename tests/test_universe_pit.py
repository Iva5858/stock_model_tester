"""Point-in-time membership logic (offline)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.universe import _pit_mask  # noqa: E402


def test_pit_mask_windows_reuse_and_coverage():
    idx = pd.bdate_range("2005-01-03", "2005-12-30")
    cols = pd.Index(["KEEP", "LEFT", "REUSED", "NOPRICE"])
    iv = pd.DataFrame({
        "ticker": ["KEEP", "LEFT", "REUSED", "NOPRICE", "SEED"],
        "start": pd.to_datetime(["1996-01-02", "2003-05-01", "2004-01-02", "2005-01-03", "1996-01-02"]),
        "end": pd.to_datetime([None, "2005-06-01", "2005-03-01", None, "1996-02-01"]),
    })
    first = pd.Series({"KEEP": pd.Timestamp("2000-01-03"), "LEFT": pd.Timestamp("1999-01-04"),
                       "REUSED": pd.Timestamp("2010-01-04"), "NOPRICE": pd.NaT})
    mask, info = _pit_mask(idx, cols, iv, first)
    assert mask["KEEP"].all()
    assert mask.loc[:"2005-05-31", "LEFT"].all() and not mask.loc["2005-06-01":, "LEFT"].any()
    assert not mask["REUSED"].any() and info["stints_dropped_reuse"] == ["REUSED"]
    assert not mask["NOPRICE"].any()
    assert info["all_members"].iloc[0] == 4          # coverage denominator counts unpriced members
