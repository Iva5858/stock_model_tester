"""SEC EDGAR filing metadata: 8-K item 2.02 ("Results of Operations and
Financial Condition") events, and every filing's form, items, acceptance
time and size (``load_filings``, used by the v9 filing-event providers).

Source: the EDGAR company submissions API
(``https://data.sec.gov/submissions/CIK##########.json`` plus the older
pages listed under ``filings.files``). Ticker -> CIK comes from
``https://www.sec.gov/files/company_tickers.json``.

Everything is cached under ``data/cache/sec/filings/``:
  * ``company_tickers.json``          the ticker map
  * ``json/<CIK>.json`` / ``json/<page>.json``  raw submissions pages
  * ``earnings_8k.parquet``           parsed events, one row per filing
  * ``filings_all.parquet``           every filing's metadata (``load_filings``)

Caveats (point in time)
-----------------------
* The ticker map is today's; a company whose CIK changed (re-incorporation,
  spin-off successor) only has the filings of its current CIK.
* ``load_filings`` repairs most of that with point-in-time ticker -> CIK
  segments from the insider-trading data sets (2006 onward, see
  ``ticker_cik_segments``): predecessor CIKs of holding-company
  reorganisations and the old owners of reused tickers. Before 2006 the
  earliest 2006 CIK is assumed; a ticker never in either source is unmatched.
* Before about 2002 EDGAR stores no acceptance time, only the filing date
  at 00:00 Eastern; callers must treat that as "time unknown".
* ``acceptanceDateTime`` is UTC (trailing "Z"; checked: Apple's 16:30 ET
  releases show 20:30Z in summer and 21:30Z in winter). The parsed column
  ``accepted_et`` is converted to naive America/New_York time.

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pandas as pd

from ._http import USER_AGENT
from .universe import latest_snapshot

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache" / "sec" / "filings"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
MAX_RPS = 8.0
FORMS = ("8-K", "8-K/A")
ITEM = "2.02"

_last_request = [0.0]
_rate_lock = threading.Lock()


def _get(url: str, retries: int = 4):
    """GET ``url`` from SEC at <= ``MAX_RPS`` requests a second, retrying with
    backoff; returns the ``requests`` response (HTTP 200)."""
    import requests

    for attempt in range(retries):
        with _rate_lock:   # thread-safe: callers may fetch from a small thread pool
            wait = 1.0 / MAX_RPS - (time.monotonic() - _last_request[0])
            if wait > 0:
                time.sleep(wait)
            _last_request[0] = time.monotonic()
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT,
                                           "Accept-Encoding": "gzip, deflate"}, timeout=30)
        except requests.RequestException as exc:
            logger.warning("SEC request failed (%s): %s", url, exc)
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            raise FileNotFoundError(url)
        logger.warning("SEC %s -> HTTP %s, retrying", url, r.status_code)
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"SEC request kept failing: {url}")


def _get_json(url: str, retries: int = 4) -> dict:
    return _get(url, retries).json()


def _cached_json(url: str, path: Path, refresh: bool) -> dict:
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    data = _get_json(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def snapshot_tickers() -> list[str]:
    return pd.read_csv(latest_snapshot())["ticker"].tolist()


def ticker_to_cik(refresh: bool = False, cache_dir: Path = CACHE_DIR) -> dict[str, int]:
    """Map yfinance-style tickers (``BRK-B``) to CIK numbers."""
    raw = _cached_json(TICKERS_URL, Path(cache_dir) / "company_tickers.json", refresh)
    out: dict[str, int] = {}
    for row in raw.values():
        t = str(row["ticker"]).upper().replace(".", "-")
        out.setdefault(t, int(row["cik_str"]))
    return out


def _columns_to_frame(block: dict) -> pd.DataFrame:
    keys = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "items",
            "size"]
    if not block or "form" not in block:
        return pd.DataFrame(columns=keys)
    return pd.DataFrame({k: block.get(k, [None] * len(block["form"])) for k in keys})


def company_filings(cik: int, refresh: bool = False, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Every filing of one company (recent page plus the older pages)."""
    jdir = Path(cache_dir) / "json"
    name = f"CIK{cik:010d}.json"
    main = _cached_json(SUBMISSIONS_URL.format(name=name), jdir / name, refresh)
    frames = [_columns_to_frame(main.get("filings", {}).get("recent", {}))]
    for f in main.get("filings", {}).get("files", []):
        page = f["name"]
        try:
            frames.append(_columns_to_frame(
                _cached_json(SUBMISSIONS_URL.format(name=page), jdir / page, refresh)))
        except FileNotFoundError:
            logger.warning("Missing submissions page %s", page)
    df = pd.concat(frames, ignore_index=True)
    df["cik"] = cik
    return df


def parse_acceptance(s: pd.Series) -> pd.Series:
    """EDGAR acceptanceDateTime (UTC, "...Z") -> naive America/New_York."""
    ts = pd.to_datetime(s.astype(str), errors="coerce", utc=True, format="ISO8601")
    return ts.dt.tz_convert("America/New_York").dt.tz_localize(None)


def earnings_events(df: pd.DataFrame) -> pd.DataFrame:
    """Keep 8-K / 8-K/A filings whose items include 2.02."""
    items = df["items"].fillna("").astype(str)
    has = items.str.split(",").apply(lambda xs: ITEM in [x.strip() for x in xs])
    ev = df[df["form"].isin(FORMS) & has].copy()
    ev["accepted_et"] = parse_acceptance(ev["acceptanceDateTime"])
    ev["filingDate"] = pd.to_datetime(ev["filingDate"], errors="coerce")
    return ev


def load_earnings_filings(tickers: list[str] | None = None, refresh: bool = False,
                          cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Parsed 8-K item 2.02 events for ``tickers`` (default: S&P 500 snapshot).

    Columns: ticker, cik, form, items, accessionNumber, filingDate,
    acceptanceDateTime (raw), accepted_et (naive Eastern). Unmatched tickers
    are listed in ``df.attrs["unmatched"]``.
    """
    cache_dir = Path(cache_dir)
    tickers = list(tickers) if tickers is not None else snapshot_tickers()
    out_path = cache_dir / "earnings_8k.parquet"
    if out_path.exists() and not refresh:
        df = pd.read_parquet(out_path)
        meta = cache_dir / "earnings_8k_meta.json"
        unmatched = json.loads(meta.read_text())["unmatched"] if meta.exists() else []
        known = set(df["ticker"]) | set(unmatched)
        missing = [t for t in tickers if t not in known]
        if not missing:
            df = df[df["ticker"].isin(tickers)].reset_index(drop=True)
            df.attrs["unmatched"] = [t for t in unmatched if t in tickers]
            return df

    cmap = ticker_to_cik(refresh=refresh, cache_dir=cache_dir)
    frames, unmatched = [], []
    for i, t in enumerate(tickers):
        cik = cmap.get(t.upper()) or cmap.get(t.upper().replace("-", ""))
        if cik is None:
            unmatched.append(t)
            continue
        if i % 50 == 0:
            logger.info("EDGAR submissions %d/%d (%s)", i, len(tickers), t)
        ev = earnings_events(company_filings(cik, refresh=refresh, cache_dir=cache_dir))
        ev.insert(0, "ticker", t)
        frames.append(ev)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df = df.sort_values(["ticker", "accepted_et"]).reset_index(drop=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    (cache_dir / "earnings_8k_meta.json").write_text(json.dumps({"unmatched": unmatched}))
    if unmatched:
        logger.warning("No CIK for %d tickers: %s", len(unmatched), unmatched)
    df.attrs["unmatched"] = unmatched
    return df



# ── every filing's metadata (v9 filing-event signals) ───────────────────────

SEGMENTS_VERSION = 2


def _insider_symbol_counts() -> pd.DataFrame:
    """(sym, cik, year) -> number of insider P/S rows, from the cached
    insider data sets (empty if they are not cached)."""
    from .sec_insider import PARSED_DIR, PARSER_VERSION, normalize_ticker

    files = sorted(f for f in PARSED_DIR.glob(f"*_v{PARSER_VERSION}.parquet"))
    if not files:
        return pd.DataFrame(columns=["sym", "cik", "first", "year", "n"])
    d = pd.concat([pd.read_parquet(f, columns=["issuer_cik", "issuer_symbol", "filing_date"])
                   for f in files], ignore_index=True).dropna()
    d["sym"] = d["issuer_symbol"].astype(str).map(normalize_ticker)
    d["cik"] = d["issuer_cik"].astype(int)
    d["year"] = d["filing_date"].dt.year
    first = d.groupby(["sym", "cik"])["filing_date"].min().rename("first")
    out = d.groupby(["sym", "cik", "year"]).size().rename("n").reset_index()
    return out.merge(first.reset_index(), on=["sym", "cik"])


def cik_segments(counts: pd.DataFrame, current_cik: int | None,
                 current_first: pd.Timestamp | None) -> list[tuple[int, pd.Timestamp | None]]:
    """Point-in-time CIKs of one ticker as ``[(cik, start), ...]`` sorted by
    start; each runs until the next one's start (the first runs from the
    beginning of time).

    ``counts``: that ticker's rows of ``_insider_symbol_counts``. A CIK counts
    only if it files the most insider rows under the ticker in some year
    (so a stray mistyped symbol never takes over); it starts on its first
    insider filing under the ticker. ``current_cik`` (today's SEC map) is
    appended from ``current_first`` (its first filing) when it is not among
    them and started later than all of them; with no insider data it is used
    alone.
    """
    segs: list[tuple[int, pd.Timestamp | None]] = []
    if len(counts):
        dom = counts.sort_values(["year", "n", "cik"], ascending=[True, False, True]) \
            .drop_duplicates("year")["cik"].unique()
        firsts = counts.drop_duplicates("cik").set_index("cik")["first"]
        segs = sorted(((int(c), pd.Timestamp(firsts[c])) for c in dom), key=lambda x: x[1])
    if current_cik is not None and current_cik not in [c for c, _ in segs]:
        if not segs:
            segs = [(current_cik, None)]
        elif current_first is not None and current_first > segs[-1][1]:
            segs.append((current_cik, pd.Timestamp(current_first)))
    if segs:
        segs[0] = (segs[0][0], None)
    return segs


def _segment_filings(segs, refresh: bool, cache_dir: Path) -> pd.DataFrame:
    frames = []
    for k, (cik, start) in enumerate(segs):
        f = filings_frame(company_filings(cik, refresh=refresh, cache_dir=cache_dir))
        when = f["accepted_et"].fillna(f["filingDate"])
        keep = pd.Series(True, index=f.index)
        if start is not None:
            keep &= when >= start
        if k + 1 < len(segs):
            keep &= when < segs[k + 1][1]
        frames.append(f[keep])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FILINGS_COLUMNS[1:])

FILINGS_COLUMNS = ["ticker", "cik", "form", "items", "accessionNumber", "filingDate", "reportDate",
                   "accepted_et", "size"]


def filings_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Typed metadata of one company's raw submissions rows."""
    out = pd.DataFrame({
        "cik": df["cik"].astype(int),
        "form": df["form"].astype(str),
        "items": df["items"].fillna("").astype(str),
        "accessionNumber": df["accessionNumber"].astype(str),
        "filingDate": pd.to_datetime(df["filingDate"], errors="coerce"),
        "reportDate": pd.to_datetime(df["reportDate"].replace("", None), errors="coerce"),
        "accepted_et": parse_acceptance(df["acceptanceDateTime"]),
        "size": pd.to_numeric(df["size"], errors="coerce"),
    })
    return out.drop_duplicates("accessionNumber").reset_index(drop=True)


def load_filings(tickers: list[str] | None = None, forms: tuple[str, ...] | list[str] | None = None,
                 refresh: bool = False, cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """Every EDGAR filing of ``tickers`` (default: S&P 500 snapshot), one row each.

    Columns: ticker, cik, form, items (comma-separated 8-K items), accessionNumber,
    filingDate, reportDate, accepted_et (naive Eastern), size (bytes of the whole
    submission). ``forms`` filters the form types (exact match). Each ticker's
    filings come from its point-in-time CIK segments (``cik_segments``); the
    segments are in ``df.attrs["segments"]``. The parsed rows of all forms are
    cached in ``filings_all.parquet``; tickers not yet in the cache are added from
    the cached submissions JSON (downloading only missing pages).
    Unmatched tickers are listed in ``df.attrs["unmatched"]``.
    """
    cache_dir = Path(cache_dir)
    tickers = list(tickers) if tickers is not None else snapshot_tickers()
    out_path, meta_path = cache_dir / "filings_all.parquet", cache_dir / "filings_all_meta.json"
    cached, done, unmatched = pd.DataFrame(columns=FILINGS_COLUMNS), set(), []
    segments: dict = {}
    if out_path.exists() and meta_path.exists() and not refresh:
        meta = json.loads(meta_path.read_text())
        if meta.get("version") == SEGMENTS_VERSION:
            cached = pd.read_parquet(out_path)
            done, unmatched, segments = set(meta["done"]), list(meta["unmatched"]), meta["segments"]
    missing = [t for t in dict.fromkeys(tickers) if t not in done and t not in unmatched]
    if missing:
        cmap = ticker_to_cik(refresh=refresh, cache_dir=cache_dir)
        counts = _insider_symbol_counts()
        by_sym = dict(tuple(counts.groupby("sym"))) if len(counts) else {}
        frames = [cached] if len(cached) else []
        for i, t in enumerate(missing):
            cik = cmap.get(t.upper()) or cmap.get(t.upper().replace("-", ""))
            first = None
            if cik is not None:
                acc = filings_frame(company_filings(cik, refresh=refresh, cache_dir=cache_dir))
                first = acc["accepted_et"].fillna(acc["filingDate"]).min() if len(acc) else None
            segs = cik_segments(by_sym.get(t.upper(), pd.DataFrame()), cik, first)
            if not segs:
                unmatched.append(t)
                continue
            if i % 50 == 0:
                logger.info("EDGAR filings %d/%d (%s)", i, len(missing), t)
            f = _segment_filings(segs, refresh, cache_dir)
            f.insert(0, "ticker", t)
            frames.append(f)
            done.add(t)
            segments[t] = [[c, None if s is None else str(s)] for c, s in segs]
        cached = pd.concat(frames, ignore_index=True)[FILINGS_COLUMNS] if frames else cached
        cached = cached.sort_values(["ticker", "accepted_et"], kind="stable").reset_index(drop=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(out_path)
        meta_path.write_text(json.dumps({"version": SEGMENTS_VERSION, "done": sorted(done),
                                         "unmatched": sorted(set(unmatched)), "segments": segments}))
        if unmatched:
            logger.warning("No CIK for %d tickers: %s", len(unmatched), sorted(set(unmatched)))
    df = cached[cached["ticker"].isin(tickers)]
    if forms is not None:
        df = df[df["form"].isin(list(forms))]
    df = df.reset_index(drop=True)
    df.attrs["unmatched"] = sorted(t for t in set(unmatched) if t in set(tickers))
    df.attrs["segments"] = {t: segments[t] for t in tickers if t in segments}
    return df
