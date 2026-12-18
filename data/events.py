"""Event and market-state data: FOMC dates, VIX term structure, dividends.

All downloads are cached under ``data/cache/``. ``data/`` imports nothing
from the rest of the project.
"""
from __future__ import annotations

import logging
import re
import urllib.request
from pathlib import Path

import pandas as pd

from ._http import USER_AGENT
from .panel import DEFAULT_CACHE

logger = logging.getLogger(__name__)

_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"], start=1)}
_UA = {"User-Agent": USER_AGENT}


def _month(name: str) -> int | None:
    """Month number from a full or abbreviated name ('Feb', 'Sept.', 'September')."""
    key = name.strip().rstrip(".")[:3].lower()
    for full, num in _MONTHS.items():
        if full[:3].lower() == key:
            return num
    return None


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers=_UA)
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")


def parse_fomc_heading(text: str) -> tuple[pd.Timestamp, bool] | None:
    """Parse e.g. 'April/May 30-1 Meeting - 2019' -> (2019-05-01, scheduled=True).

    The announcement is on the final day of the meeting. Conference calls are
    ignored; '(unscheduled)' and '(cancelled)' meetings are flagged as not
    scheduled.
    """
    # 'July 31-August 1 Meeting - 2012': month name inside the range
    m2 = re.match(r"\s*([A-Za-z]+)\.?\s+(\d{1,2})\s*-\s*([A-Za-z]+)\.?\s+(\d{1,2})\s*(\([a-z]+\))?\s*Meeting\s*-\s*(\d{4})",
                  text)
    if m2:
        _, _, mon2, day2, note2, year2 = m2.groups()
        mm = _month(mon2)
        return (pd.Timestamp(int(year2), mm, int(day2)), note2 is None) if mm else None
    m = re.match(r"\s*([A-Za-z]+)\.?(?:/([A-Za-z]+)\.?)?\s+(\d{1,2})(?:-(\d{1,2}))?\s*(\([a-z]+\))?\s*Meeting\s*-\s*(\d{4})",
                 text)
    if not m:
        return None
    month1, month2, d1, d2, note, year = m.groups()
    month = _month(month2) if (month2 and d2) else _month(month1)
    if month is None:
        return None
    day = int(d2 or d1)
    scheduled = note is None
    return pd.Timestamp(int(year), month, day), scheduled


def _parse_calendar_page(html: str) -> list[tuple[pd.Timestamp, bool]]:
    """The current calendar page (recent years) uses month/date blocks under year headings."""
    out = []
    pieces = re.split(r"<h4><a id=\"\d+\">(\d{4}) FOMC Meetings</a>", html)
    for i in range(1, len(pieces) - 1, 2):
        year = int(pieces[i])
        block = pieces[i + 1]
        months = re.findall(r"fomc-meeting__month[^>]*><strong>([^<]+)</strong>", block)
        dates = re.findall(r"fomc-meeting__date[^>]*>([^<]+)<", block)
        for mon, dt in zip(months, dates):
            mon, dt = mon.strip(), dt.strip()
            # Anything beyond digits/dash/asterisk (e.g. '22 (notation vote)',
            # '(unscheduled)', '(cancelled)') is not a scheduled meeting.
            unscheduled = bool(re.search(r"[A-Za-z]", dt))
            nums = re.findall(r"\d+", dt)
            if not nums:
                continue
            last_month = _month(mon.split("/")[-1])
            if last_month is None:
                continue
            out.append((pd.Timestamp(year, last_month, int(nums[-1])), not unscheduled))
    return out


def load_fomc_dates(cache_dir: Path | str = DEFAULT_CACHE, refresh: bool = False,
                    first_year: int = 2000, scheduled_only: bool = True) -> pd.DatetimeIndex:
    """Announcement dates of FOMC meetings (final meeting day), 2000 onwards."""
    cache = Path(cache_dir) / "fomc_dates.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
    else:
        rows = []
        year = first_year
        while True:
            try:
                html = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm")
            except Exception:
                break  # recent years are only on the calendar page
            for h in re.findall(r"<h5[^>]*>([^<]*)</h5>", html):
                parsed = parse_fomc_heading(h)
                if parsed:
                    rows.append(parsed)
            year += 1
        rows += [r for r in _parse_calendar_page(_get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"))
                 if r[0].year >= year]
        df = pd.DataFrame(rows, columns=["date", "scheduled"]).drop_duplicates("date").sort_values("date")
        # The archive occasionally lists one meeting under two adjacent dates
        # (e.g. 15 and 16 Sept 2003): keep the later (announcement) date.
        sched = df[df["scheduled"]]
        dup = sched["date"].diff(-1).abs() <= pd.Timedelta(days=3)
        df = df.drop(sched.index[dup.to_numpy()])
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    if scheduled_only:
        df = df[df["scheduled"]]
    return pd.DatetimeIndex(df["date"])


def load_vix_term(start: str = "2000-01-01", end: str | None = None,
                  cache_dir: Path | str = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    """Daily closes of ^VIX (30-day implied vol) and ^VIX3M (3-month; from Dec 2007)."""
    cache = Path(cache_dir) / "vix_term.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
    else:
        import yfinance as yf
        raw = yf.download(["^VIX", "^VIX3M"], start="1990-01-01", auto_adjust=False, progress=False)
        df = raw["Close"].rename(columns={"^VIX": "vix", "^VIX3M": "vix3m"})
        df.index = pd.DatetimeIndex(df.index).tz_localize(None)
        df.index.name = "date"
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df.loc[start:end] if end else df.loc[start:]


def load_dividends(tickers: list[str], cache_dir: Path | str = DEFAULT_CACHE,
                   refresh: bool = False) -> pd.DataFrame:
    """Ex-dividend events as a date x ticker frame of cash amounts (NaN = none)."""
    cache = Path(cache_dir) / "dividends.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        missing = [t for t in tickers if t not in df.columns]
    else:
        df, missing = None, list(tickers)
    if missing:
        import yfinance as yf
        frames = []
        for i in range(0, len(missing), 100):
            chunk = missing[i:i + 100]
            logger.info("Downloading dividend history for %d tickers", len(chunk))
            raw = None
            for threads in (True, False):     # a failed threaded batch has no Dividends column
                raw = yf.download(chunk, start="1990-01-01", actions=True, auto_adjust=False,
                                  progress=False, group_by="column", threads=threads)
                if "Dividends" in raw.columns.get_level_values(0):
                    break
            if "Dividends" not in raw.columns.get_level_values(0):
                raise RuntimeError(f"dividend download failed for {len(chunk)} tickers "
                                   f"({chunk[0]}..{chunk[-1]})")
            div = raw["Dividends"]
            if isinstance(div, pd.Series):
                div = div.to_frame(chunk[0])
            frames.append(div)
        new = pd.concat(frames, axis=1)
        new.index = pd.DatetimeIndex(new.index).tz_localize(None)
        new = new.where(new > 0)
        df = new if df is None else df.join(new, how="outer")
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.sort_index().to_parquet(cache)
    return df[[t for t in tickers if t in df.columns]]
