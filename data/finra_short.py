"""FINRA Reg SHO daily short-sale volume for S&P 500 (point-in-time) tickers.

Source: FINRA's free daily files
``https://cdn.finra.org/equity/regsho/daily/{FNSQ,FNYX}shvolYYYYMMDD.txt``,
the Nasdaq and NYSE trade reporting facilities (off-exchange trades
reported to FINRA), from 2009-08-05. Pipe-delimited; the header is
``Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market`` (files
before about 2011 lack ``ShortExemptVolume``), older files end with a
row-count footer line, and a few lack the header line. Holidays and
weekends answer HTTP 403/404 (or an XML error page).

Cached compactly under ``data/cache/finra/``:
  * ``short_<YEAR>.parquet``  date, symbol, short_volume, total_volume,
    summed over the two venues, only symbols ever in ``sp500_pit``
  * ``days.parquet``          every weekday checked, with how many of the
    two files existed (0 = holiday), so downloads resume

Symbols: FINRA writes class shares as ``BRK.B`` (older files) or ``BF/B``
(newer); the panel uses Yahoo's ``BRK-B``. ``normalize_symbol`` maps ``.``,
``/`` and spaces to ``-``.

Point in time: day *d*'s file is posted the evening of *d*; consumers must
use it from session *d+1* only (the provider applies that lag).

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import io
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ._http import USER_AGENT
from .universe import latest_snapshot, pit_membership_intervals

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache" / "finra"
URL = "https://cdn.finra.org/equity/regsho/daily/{venue}shvol{ymd}.txt"
VENUES = ("FNSQ", "FNYX")
FIRST_DAY = pd.Timestamp("2009-08-05")
MAX_RPS = 5.0
RECHECK_DAYS = 7          # calendar days before today whose results are re-checked
COLUMNS = ["date", "symbol", "short_volume", "total_volume"]
HEADER_OLD = ["Date", "Symbol", "ShortVolume", "TotalVolume", "Market"]
HEADER_NEW = ["Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume", "Market"]

_lock = threading.Lock()
_last_request = [0.0]


def normalize_symbol(sym: str) -> str:
    """FINRA symbol -> panel (Yahoo) ticker: ``BRK.B``/``BF/B``/``BRK B`` -> ``BRK-B``."""
    s = str(sym).strip().upper()
    for ch in (".", "/", " "):
        s = s.replace(ch, "-")
    return s


def universe_symbols() -> set[str]:
    """Every ticker ever in the S&P 500 history file or today's snapshot, plus SPY."""
    iv = pit_membership_intervals()
    snap = pd.read_csv(latest_snapshot())
    return set(iv["ticker"]) | {normalize_symbol(t) for t in snap["ticker"]} | {"SPY"}


def parse_file(text: str, symbols: set[str] | None = None) -> pd.DataFrame:
    """One venue file -> date, symbol, short_volume, total_volume (footer dropped)."""
    if not text or "|" not in text:
        return pd.DataFrame(columns=COLUMNS)
    first = text.lstrip().split("\n", 1)[0].split("|")
    if first[0].strip().isdigit():          # a few files (e.g. FNSQ 2010-11-22) lack the header
        text = "|".join(HEADER_NEW if len(first) == 6 else HEADER_OLD) + "\n" + text
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Date"].str.fullmatch(r"\d{8}") & (df.get("Symbol", "") != "")]
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], format="%Y%m%d"),
        "symbol": df["Symbol"].map(normalize_symbol),
        "short_volume": pd.to_numeric(df["ShortVolume"], errors="coerce"),
        "total_volume": pd.to_numeric(df["TotalVolume"], errors="coerce"),
    }).dropna(subset=["short_volume", "total_volume"])
    if symbols is not None:
        out = out[out["symbol"].isin(symbols)]
    return out.reset_index(drop=True)


def combine_venues(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum short and total volume over the venue files of one day."""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    return (df.groupby(["date", "symbol"], as_index=False)[["short_volume", "total_volume"]].sum()
            [COLUMNS])


def _get(url: str, retries: int = 5) -> str | None:
    """Text of ``url``; ``None`` when the file does not exist (403/404)."""
    import requests

    for attempt in range(retries):
        with _lock:
            wait = 1.0 / MAX_RPS - (time.monotonic() - _last_request[0])
            if wait > 0:
                time.sleep(wait)
            _last_request[0] = time.monotonic()
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT,
                                           "Accept-Encoding": "gzip, deflate"}, timeout=60)
        except requests.RequestException as exc:
            logger.warning("FINRA request failed (%s): %s", url, exc)
            time.sleep(2 ** (attempt + 1))
            continue
        if r.status_code == 200:
            # an XML error page served with 200 means no file
            return None if r.text.lstrip().startswith("<") else r.text
        if r.status_code in (403, 404):
            return None
        logger.warning("FINRA %s -> HTTP %s, retrying", url, r.status_code)
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"FINRA request kept failing: {url}")


def fetch_day(day: pd.Timestamp, symbols: set[str] | None) -> tuple[pd.DataFrame, int]:
    """Both venue files of ``day``, parsed and summed; also how many files existed."""
    ymd = pd.Timestamp(day).strftime("%Y%m%d")
    frames, n = [], 0
    for venue in VENUES:
        text = _get(URL.format(venue=venue, ymd=ymd))
        if text is None:
            continue
        try:
            frames.append(parse_file(text, symbols))
        except Exception as exc:  # noqa: BLE001 - one malformed file must not stop a long download
            logger.error("FINRA %s %s: unparseable file (%s); counted as missing", venue, ymd, exc)
            continue
        n += 1
    df = combine_venues(frames)
    # Use the requested date: a file always describes its own day.
    df["date"] = pd.Timestamp(day)
    return df, n


def _year_path(cache_dir: Path, year: int) -> Path:
    return cache_dir / f"short_{year}.parquet"


def _read_days(cache_dir: Path) -> pd.DataFrame:
    p = cache_dir / "days.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "n_files": pd.Series(dtype=int)})


def _flush(cache_dir: Path, rows: list[pd.DataFrame], days: pd.DataFrame,
           checked: dict[pd.Timestamp, int]) -> pd.DataFrame:
    """Merge newly fetched rows into the per-year files and the day manifest."""
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLUMNS)
    refetched = set(checked)
    for year in sorted({d.year for d in checked}):
        path = _year_path(cache_dir, year)
        old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
        old = old[~old["date"].isin(refetched)]
        add = new[new["date"].dt.year == year] if len(new) else new
        merged = pd.concat([old, add], ignore_index=True).sort_values(["date", "symbol"])
        merged["short_volume"] = merged["short_volume"].astype("int64")
        merged["total_volume"] = merged["total_volume"].astype("int64")
        merged["date"] = pd.to_datetime(merged["date"])
        merged.reset_index(drop=True).to_parquet(path, index=False)
    upd = pd.DataFrame({"date": list(checked), "n_files": list(checked.values())})
    days = pd.concat([days[~days["date"].isin(refetched)], upd], ignore_index=True)
    days = days.sort_values("date").reset_index(drop=True)
    days.to_parquet(cache_dir / "days.parquet", index=False)
    return days


def download(start: str | pd.Timestamp = FIRST_DAY, end: str | pd.Timestamp | None = None,
             refresh: bool = False, cache_dir: Path | str = CACHE_DIR, workers: int = 4,
             flush_every: int = 40, symbols: set[str] | None = None) -> pd.DataFrame:
    """Fetch every weekday from ``start`` to ``end`` that is not cached yet.

    Resumable: days already in ``days.parquet`` are skipped unless they fall
    within ``RECHECK_DAYS`` of today (late or corrected files). Returns the
    day manifest.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbols = universe_symbols() if symbols is None else symbols
    today = pd.Timestamp.today().normalize()
    end = min(pd.Timestamp(end), today) if end is not None else today
    start = max(pd.Timestamp(start), FIRST_DAY)
    days = _read_days(cache_dir)
    done = set() if refresh else set(days.loc[days["date"] < today - pd.Timedelta(days=RECHECK_DAYS), "date"])
    todo = [d for d in pd.bdate_range(start, end) if d not in done]
    logger.info("FINRA short volume: %d weekdays to fetch (%d cached)", len(todo), len(done))
    for i in range(0, len(todo), flush_every):
        chunk = todo[i:i + flush_every]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda d: fetch_day(d, symbols), chunk))
        rows = [df for df, _ in results if len(df)]
        checked = {d: n for d, (_, n) in zip(chunk, results)}
        days = _flush(cache_dir, rows, days, checked)
        logger.info("FINRA short volume: through %s (%d/%d)", chunk[-1].date(),
                    min(i + flush_every, len(todo)), len(todo))
    return days


def load_short_volume(start: str | None = None, end: str | None = None,
                      cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Cached rows (date, symbol, short_volume, total_volume); no network access."""
    cache_dir = Path(cache_dir)
    paths = sorted(cache_dir.glob("short_*.parquet"))
    if start is not None:
        paths = [p for p in paths if int(p.stem.split("_")[1]) >= pd.Timestamp(start).year]
    if end is not None:
        paths = [p for p in paths if int(p.stem.split("_")[1]) <= pd.Timestamp(end).year]
    if not paths:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


if __name__ == "__main__":  # pragma: no cover - manual full download
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    download()
