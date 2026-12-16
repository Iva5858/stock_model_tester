"""CFTC Commitments of Traders, legacy futures-only report (suite v9, trial 202).

``load_cot("13874A")`` returns one row per weekly report for one contract
market: the report ("as of") date, normally a Tuesday, the non-commercial
long and short positions, open interest, and ``release_date``: the date the
report became public.

Source: the CFTC's compressed historical files,
``https://www.cftc.gov/files/dea/history/deacot1986_2016.zip`` (one file for
1986-2016) and ``deacot{YEAR}.zip`` for 2017 onward. They are cached under
``data/cache/cftc/``; with ``refresh=True`` only the current and previous
year are downloaded again (older files never change).

Contract: CFTC contract market code ``13874A`` is the E-mini S&P 500 (from
1997-09-16). Its name changed over time ("E-MINI S&P 500 STOCK INDEX -
INTERNATIONAL MONETARY MARKET" to 2000-08, "... - CHICAGO MERCANTILE
EXCHANGE" after, "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE" lately), so
rows are selected by code, never by name.

Release dates: normally the Friday after the Tuesday report date, 15:30 ET.
A federal holiday between the report date and that Friday moves the release
to the next business day. Government shutdowns delayed reports for weeks;
the published catch-up dates are in ``_SHUTDOWN_RELEASES`` (2025, from the
CFTC's "COT Historical Special Announcements" page), built from the
announced schedule (2019: one report each Tuesday and Friday from
2019-02-01), or bounded conservatively (2013: the CFTC only said it would
be current by the 2013-11-08 release, so every delayed report is dated then).

``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import io
import logging
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from ._http import USER_AGENT

logger = logging.getLogger(__name__)

DEFAULT_CACHE = Path(__file__).parent / "cache" / "cftc"
EMINI_SP500 = "13874A"
_BASE = "https://www.cftc.gov/files/dea/history/"
_HIST_FILE = "deacot1986_2016.zip"
_FIRST_ANNUAL = 2017

_COLS = {"Market and Exchange Names": "market",
         "As of Date in Form YYYY-MM-DD": "report_date",
         "CFTC Contract Market Code": "code",
         "Open Interest (All)": "open_interest",
         "Noncommercial Positions-Long (All)": "noncomm_long",
         "Noncommercial Positions-Short (All)": "noncomm_short"}


def _shutdown_releases() -> dict[pd.Timestamp, pd.Timestamp]:
    out: dict[pd.Timestamp, pd.Timestamp] = {}
    # 2013 (Oct 1-16): published "on a rolling basis", current by the Nov 8 release.
    for d in pd.date_range("2013-10-01", "2013-10-29", freq="7D"):
        out[d] = pd.Timestamp("2013-11-08")
    # 2025 (Oct 1-Nov 12): CFTC catch-up table of 2025-12-09.
    for rep, rel in [("2025-09-30", "2025-11-19"), ("2025-10-07", "2025-11-21"),
                     ("2025-10-14", "2025-11-25"), ("2025-10-21", "2025-12-02"),
                     ("2025-10-28", "2025-12-05"), ("2025-11-04", "2025-12-09"),
                     ("2025-11-10", "2025-12-10"), ("2025-11-18", "2025-12-12"),
                     ("2025-11-25", "2025-12-15"), ("2025-12-02", "2025-12-17"),
                     ("2025-12-09", "2025-12-19"), ("2025-12-16", "2025-12-23")]:
        out[pd.Timestamp(rep)] = pd.Timestamp(rel)
    return out


_SHUTDOWN_RELEASES = _shutdown_releases()


def release_dates(report_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Public release date of each report: the Friday after it (report + 3
    days for a Tuesday), moved one business day per federal holiday in
    between, or the shutdown catch-up date."""
    report_dates = pd.DatetimeIndex(report_dates)
    if len(report_dates) == 0:
        return report_dates
    hol = USFederalHolidayCalendar().holidays(report_dates.min() - pd.Timedelta(days=7),
                                              report_dates.max() + pd.Timedelta(days=21))
    bday = CustomBusinessDay(holidays=hol)
    # 2018-19: the backlog from the 2018-12-24 report was published in order,
    # the first on 2019-02-01, then one report each Tuesday and Friday until current.
    slots = iter(d for d in pd.date_range("2019-02-01", "2019-04-30") if d.day_of_week in (1, 4))
    backlog = {}
    for d in sorted(report_dates[(report_dates >= "2018-12-24") & (report_dates <= "2019-04-30")]):
        rel = next(slots)
        if rel <= d + pd.Timedelta(days=3):
            break
        backlog[d] = rel
    out = []
    for d in report_dates:
        if d in backlog:
            out.append(backlog[d])
            continue
        if d in _SHUTDOWN_RELEASES:
            out.append(_SHUTDOWN_RELEASES[d])
            continue
        friday = d + pd.Timedelta(days=(4 - d.day_of_week) % 7 or 7)
        n_hol = int(((hol > d) & (hol <= friday)).sum())
        rel = friday + n_hol * bday if n_hol else friday
        out.append(pd.Timestamp(rel))
    return pd.DatetimeIndex(out)


def parse_cot_text(raw: bytes | str) -> pd.DataFrame:
    """Parse one legacy futures-only text file (comma separated, quoted header)."""
    text = raw.decode("latin-1") if isinstance(raw, bytes) else raw
    df = pd.read_csv(io.StringIO(text), dtype=str, low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in _COLS if c not in df.columns]
    if missing:
        raise ValueError(f"COT file lacks columns {missing}")
    df = df[list(_COLS)].rename(columns=_COLS)
    df["code"] = df["code"].str.strip()
    df["market"] = df["market"].str.strip()
    df["report_date"] = pd.to_datetime(df["report_date"].str.strip())
    for c in ("open_interest", "noncomm_long", "noncomm_short"):
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce").astype(float)
    return df


def _fetch(name: str, cache_dir: Path, refresh: bool, timeout: float) -> bytes | None:
    path = cache_dir / name
    if path.exists() and not refresh:
        return path.read_bytes()
    req = urllib.request.Request(_BASE + name, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            logger.warning("CFTC file %s not found", name)
            return None
        raise
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _read_zip(data: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return parse_cot_text(zf.read(zf.namelist()[0]))


def load_cot(code: str = EMINI_SP500, refresh: bool = False,
             cache_dir: Path | str = DEFAULT_CACHE, timeout: float = 120.0,
             last_year: int | None = None) -> pd.DataFrame:
    """All weekly reports of one contract market, sorted by report date.

    Columns: market, open_interest, noncomm_long, noncomm_short,
    release_date; index: report_date.
    """
    cache_dir = Path(cache_dir)
    last_year = last_year or date.today().year
    parts = []
    hist = _fetch(_HIST_FILE, cache_dir, False, timeout)
    if hist is not None:
        parts.append(_read_zip(hist))
    for year in range(_FIRST_ANNUAL, last_year + 1):
        data = _fetch(f"deacot{year}.zip", cache_dir, refresh and year >= last_year - 1, timeout)
        if data is not None:
            parts.append(_read_zip(data))
    if not parts:
        raise ValueError("no CFTC COT files could be loaded")
    df = pd.concat(parts, ignore_index=True)
    df = df[df["code"] == code].drop(columns="code")
    if df.empty:
        raise ValueError(f"no COT rows for contract market code {code}")
    df = df.drop_duplicates("report_date", keep="last").set_index("report_date").sort_index()
    df["release_date"] = release_dates(df.index)
    return df
