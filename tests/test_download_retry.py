"""Batch price downloads: failed tickers are retried; the trader raises its open-file limit."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.panel import _failed, _retry_failed  # noqa: E402


def _raw(tickers, bad=()):
    idx = pd.bdate_range("2026-12-14", periods=3)
    cols = pd.MultiIndex.from_product([["Close", "Open"], tickers])
    df = pd.DataFrame(1.0, index=idx, columns=cols)
    for t in bad:
        df.loc[:, (slice(None), t)] = np.nan
    return df


class FakeYF:
    def __init__(self):
        self.calls = []

    def download(self, tickers, **kw):
        self.calls.append((list(tickers), kw["threads"]))
        return _raw(list(tickers))


def test_failed_tickers_are_retried_without_threads():
    yf = FakeYF()
    out = _retry_failed(yf, _raw(["A", "B", "C"], bad=["B", "C"]), ["A", "B", "C"], "2026-12-14", None)
    assert yf.calls == [(["B", "C"], False)]
    assert _failed(out, ["A", "B", "C"]) == []
    assert set(out["Close"].columns) == {"A", "B", "C"}


def test_nothing_to_retry():
    yf = FakeYF()
    raw = _raw(["A", "B"])
    assert _retry_failed(yf, raw, ["A", "B"], "2026-12-14", None) is raw and yf.calls == []


def test_an_empty_batch_is_retried_whole():
    yf = FakeYF()
    out = _retry_failed(yf, pd.DataFrame(), ["A", "B"], "2026-12-14", None)
    assert yf.calls == [(["A", "B"], False)] and _failed(out, ["A", "B"]) == []


def test_trader_raises_the_open_file_limit():
    import resource

    import trading.deploy.main as m
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert m._raise_open_file_limit() >= min(2048, hard if hard != resource.RLIM_INFINITY else 2048)
