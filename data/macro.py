"""Daily macro series from FRED's public CSV endpoint (no API key).

``load_fred_series("BAMLH0A0HYM2")`` returns a float Series indexed by
observation date. Missing values ('.' in FRED's CSV) become NaN. Publication
lags are NOT applied here: the caller (a signal provider) aligns the series
point-in-time. Downloads are cached as parquet under ``data/cache/``.

Caveat: FRED serves only about the last three years of the ICE BofA
(``BAML*``) series because of ICE licensing, whatever date range is asked for.

``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import io
import logging
import urllib.request
from pathlib import Path

import pandas as pd

from .panel import DEFAULT_CACHE

logger = logging.getLogger(__name__)

_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
_UA = {"User-Agent": "stock-research-script admin@example.org"}


def _parse_fred_csv(text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    date_col = df.columns[0]
    val_col = series_id if series_id in df.columns else df.columns[1]
    s = pd.to_numeric(df[val_col], errors="coerce").astype(float)
    s.index = pd.DatetimeIndex(pd.to_datetime(df[date_col]), name="date")
    s.name = series_id
    return s.sort_index()


def load_fred_series(series_id: str, refresh: bool = False,
                     cache_dir: Path | str = DEFAULT_CACHE, timeout: float = 30.0) -> pd.Series:
    """Full history of one FRED series (float, NaN for missing observations)."""
    cache = Path(cache_dir) / f"fred_{series_id}.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)[series_id].astype(float)
    req = urllib.request.Request(_URL.format(sid=series_id), headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    s = _parse_fred_csv(text, series_id)
    if s.empty:
        raise ValueError(f"FRED returned no observations for {series_id}")
    logger.info("FRED %s: %d obs %s..%s", series_id, len(s), s.index[0].date(), s.index[-1].date())
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(cache)
    return s
