"""Shared synthetic data for tests (deterministic, offline)."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_csv(path: Path, n: int = 150) -> None:
    """A random-walk OHLCV CSV in the CSV loader's format (seed 42)."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=idx)
    df.index.name = "date"
    df.to_csv(path)
