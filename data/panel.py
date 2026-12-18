"""Multi-asset price panels for cross-sectional research.

A ``PricePanel`` holds wide (date x ticker) DataFrames of split- and
dividend-adjusted OHLCV, so close-to-close returns are total returns.
Downloads are cached to parquet; only missing tickers or newer dates are
fetched again.

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import json

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FIELDS = ("open", "high", "low", "close", "volume")
DEFAULT_CACHE = Path(__file__).parent / "cache" / "prices"


@dataclass
class PricePanel:
    """Wide OHLCV panel plus the context needed to trade it honestly.

    Attributes
    ----------
    open, high, low, close, volume:
        date x ticker DataFrames, adjusted for splits and dividends.
    membership:
        date x ticker bool DataFrame; True when the ticker was in the
        universe on that date (point-in-time, to limit look-ahead).
    sectors:
        ticker -> sector label.
    rf_daily:
        Daily risk-free return (13-week T-bill), indexed by date.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    membership: pd.DataFrame
    sectors: dict[str, str] = field(default_factory=dict)
    rf_daily: pd.Series | None = None
    name: str = "panel"

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def returns(self, kind: str = "cc") -> pd.DataFrame:
        """Per-bar returns. kind: 'cc' close-to-close, 'co' overnight
        (close t-1 to open t), 'oc' intraday (open t to close t)."""
        if kind == "cc":
            # A gap inside a series is booked when the price returns (from the
            # last valid close); before the first / after the last valid close
            # the return stays NaN, which the engine reads as "not trading" /
            # "ended".
            inside = self.close.ffill().notna() & self.close.bfill().notna()
            return self.close.ffill().pct_change(fill_method=None).where(inside)
        if kind == "co":
            return self.open / self.close.shift(1) - 1.0
        if kind == "oc":
            return self.close / self.open - 1.0
        raise ValueError(f"Unknown return kind '{kind}'")

    def dollar_volume(self, window: int = 21) -> pd.DataFrame:
        return (self.close * self.volume).rolling(window, min_periods=window // 2).median()

    def slice(self, start=None, end=None) -> "PricePanel":
        sl = slice(start, end)
        rf = self.rf_daily.loc[sl] if self.rf_daily is not None else None
        return PricePanel(
            open=self.open.loc[sl], high=self.high.loc[sl], low=self.low.loc[sl],
            close=self.close.loc[sl], volume=self.volume.loc[sl],
            membership=self.membership.loc[sl], sectors=dict(self.sectors),
            rf_daily=rf, name=self.name,
        )

    def subset(self, tickers: list[str]) -> "PricePanel":
        cols = [t for t in tickers if t in self.close.columns]
        return PricePanel(
            open=self.open[cols], high=self.high[cols], low=self.low[cols],
            close=self.close[cols], volume=self.volume[cols],
            membership=self.membership[cols],
            sectors={t: self.sectors.get(t, "") for t in cols},
            rf_daily=self.rf_daily, name=self.name,
        )


# ── Download + cache ──────────────────────────────────────────────────────────

def _failed(raw: pd.DataFrame, chunk: list[str]) -> list[str]:
    """Tickers of a batch download that came back with no closes at all."""
    if raw.empty or "Close" not in raw.columns.get_level_values(0):
        return list(chunk)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(chunk[0])
    return [t for t in chunk if t not in close.columns or close[t].isna().all()]


def _retry_failed(yf, raw: pd.DataFrame, chunk: list[str], start: str, end: str | None) -> pd.DataFrame:
    """Download a batch's failed tickers once more, without threads (transient
    errors such as "Too many open files" fail whole groups of a threaded batch)."""
    bad = _failed(raw, chunk)
    if not bad or len(bad) == len(chunk) == 1:
        return raw
    logger.warning("Retrying %d failed tickers (%s..%s)", len(bad), bad[0], bad[-1])
    again = yf.download(bad, start=start, end=end, auto_adjust=True, progress=False,
                        group_by="column", threads=False)
    if again.empty:
        return raw
    if not isinstance(again.columns, pd.MultiIndex):      # one ticker: flat columns
        again.columns = pd.MultiIndex.from_product([again.columns, bad[:1]])
    if raw.empty:
        return again
    ok = [t for t in chunk if t not in bad]
    keep = raw.loc[:, raw.columns.get_level_values(1).isin(ok)]
    return pd.concat([keep, again], axis=1)


def _download(tickers: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        logger.info("Downloading %d tickers (%s..%s)", len(chunk), chunk[0], chunk[-1])
        raw = yf.download(chunk, start=start, end=end, auto_adjust=True,
                          progress=False, group_by="column", threads=True)
        raw = _retry_failed(yf, raw, chunk, start, end)
        if raw.empty:
            continue
        for f in FIELDS:
            sub = raw[f.capitalize()]
            if isinstance(sub, pd.Series):
                sub = sub.to_frame(chunk[0])
            out[f].append(sub)
    frames = {}
    for f in FIELDS:
        frames[f] = pd.concat(out[f], axis=1) if out[f] else pd.DataFrame()
        frames[f].index = pd.DatetimeIndex(frames[f].index).tz_localize(None)
        frames[f].index.name = "date"
    return frames


def load_ohlcv(tickers: list[str], start: str = "2000-01-01", end: str | None = None,
               cache_dir: Path | str = DEFAULT_CACHE, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Return {field: date x ticker DataFrame}, using a parquet cache.

    The cache holds the union of every ticker ever requested. A ticker is
    downloaded only if it is not cached yet; ``refresh=True`` re-downloads
    everything (use it to extend the data to today).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {f: cache_dir / f"{f}.parquet" for f in FIELDS}

    cached = {}
    if all(p.exists() for p in paths.values()):
        cached = {f: pd.read_parquet(p) for f, p in paths.items()}
    # tickers Yahoo had no data for (mostly delisted): skip them for 30 days
    unavail_path = cache_dir / "unavailable.json"
    unavail = json.loads(unavail_path.read_text()) if unavail_path.exists() else {}
    today = pd.Timestamp.today().normalize()
    skip = {t for t, d in unavail.items() if today - pd.Timestamp(d) < pd.Timedelta(days=30)}
    if refresh or not cached:
        # refresh only series that are still alive (data in the last 30 days) or not cached yet
        alive_cut = today - pd.Timedelta(days=30)
        last = cached["close"].apply(lambda c: c.last_valid_index()) if cached else pd.Series(dtype=object)
        missing = [t for t in tickers if t not in skip
                   and (t not in last.index or pd.isna(last[t]) or last[t] >= alive_cut)]
    else:
        missing = [t for t in tickers if t not in cached["close"].columns and t not in skip]

    if missing:
        fresh = _download(missing, start, end)
        got_fresh = [t for t in missing if t in fresh["close"].columns and fresh["close"][t].notna().any()]
        failed = sorted(set(missing) - set(got_fresh))
        if failed:
            logger.warning("Download failed for %d tickers (kept any cached data; skipped for 30 days): %s",
                           len(failed), failed[:20])
            unavail.update({t: str(today.date()) for t in failed
                            if not (cached and t in cached["close"].columns)})
            cache_dir.mkdir(parents=True, exist_ok=True)
            unavail_path.write_text(json.dumps(unavail, indent=0, sort_keys=True))
        if cached:
            # merge, never replace: other universes' tickers stay, failed downloads keep old data
            merged = {}
            for f in FIELDS:
                keep = cached[f].drop(columns=[t for t in got_fresh if t in cached[f].columns])
                merged[f] = keep.join(fresh[f][got_fresh], how="outer")
            cached = merged
        else:
            cached = {f: fresh[f][got_fresh] for f in FIELDS}
        for f, p in paths.items():
            cached[f].sort_index().to_parquet(p)

    got = [t for t in tickers if t in cached["close"].columns]
    lost = sorted(set(tickers) - set(got))
    if lost:
        logger.warning("No data for %d tickers: %s", len(lost), lost[:20])
    out = {}
    for f in FIELDS:
        df = cached[f][got].sort_index()
        out[f] = df.loc[start:end] if end else df.loc[start:]
    return out


def load_risk_free(start: str = "2000-01-01", end: str | None = None,
                   cache_dir: Path | str = DEFAULT_CACHE, refresh: bool = False) -> pd.Series:
    """Daily risk-free return from the 13-week T-bill yield (^IRX, in %)."""
    cache = Path(cache_dir) / "rf_irx.parquet"
    if cache.exists() and not refresh:
        irx = pd.read_parquet(cache)["irx"]
    else:
        import yfinance as yf
        raw = yf.download("^IRX", start="1990-01-01", end=end, auto_adjust=False, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        irx = close.rename("irx")
        irx.index = pd.DatetimeIndex(irx.index).tz_localize(None)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        irx.to_frame().to_parquet(cache)
    rf = (irx.ffill() / 100.0) / 252.0
    rf.name = "rf"
    return rf.loc[start:end] if end else rf.loc[start:]


# ── Fama-French factors ──────────────────────────────────────────────────────

_FF_URLS = {
    "ff5": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
}


def _read_french_zip(url: str) -> pd.DataFrame:
    import io
    import urllib.request
    import zipfile

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    # Header is the first line whose first cell is empty and contains factor names
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(",") or ln.startswith(" ,"))
    rows = []
    for ln in lines[start + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    cols = [c.strip() for c in lines[start].split(",")][1:]
    df = pd.DataFrame([r[1:] for r in rows], columns=cols,
                      index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"))
    return df.astype(float) / 100.0


def load_ff_factors(cache_dir: Path | str = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame | None:
    """Daily Fama-French 5 factors + momentum (decimal returns).

    Columns: Mkt-RF, SMB, HML, RMW, CMA, RF, Mom. Returns None if the Ken
    French data library is unreachable and nothing is cached.
    """
    cache = Path(cache_dir) / "ff_factors.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    try:
        ff5 = _read_french_zip(_FF_URLS["ff5"])
        mom = _read_french_zip(_FF_URLS["mom"])
        mom.columns = ["Mom"]
        df = ff5.join(mom, how="inner")
        df.index.name = "date"
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
        return df
    except Exception as exc:  # network or format change: degrade gracefully
        logger.warning("Fama-French download failed: %s", exc)
        return None


def clean_prices(frames: dict[str, pd.DataFrame], max_abs_ret: float = 0.75) -> dict[str, pd.DataFrame]:
    """Mask obviously bad prints.

    A close-to-close move larger than ``max_abs_ret`` that fully reverses the
    next day is treated as a data error and set to NaN, along with the rest
    of that row's fields. Non-positive prices are masked as well.
    """
    close = frames["close"].where(frames["close"] > 0)
    r = close.pct_change(fill_method=None)
    # A bad print jumps and then comes (almost) all the way back the next day.
    # A real crash followed by a partial bounce (-80% then +40%) is kept.
    round_trip = close.shift(-1) / close.shift(1)
    spike = (r.abs() > max_abs_ret) & (round_trip > 0.8) & (round_trip < 1.25)
    out = {}
    for f, df in frames.items():
        df = df.where(~spike)
        if f != "volume":
            df = df.where(df > 0)
        out[f] = df
    return out
