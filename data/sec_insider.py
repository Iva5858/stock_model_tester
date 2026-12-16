"""SEC "Insider Transactions Data Sets" (Forms 3, 4 and 5), 2006 onward.

The SEC publishes one zip per quarter at
https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
Each zip holds tab-separated tables keyed by ``ACCESSION_NUMBER``:

* ``SUBMISSION``      one row per filing (filing date, form type, issuer CIK/symbol)
* ``REPORTINGOWNER``  one row per reporting owner (owner CIK, relationship)
* ``NONDERIV_TRANS``  one row per non-derivative transaction (code, date, A/D)

This module downloads the zips (cached under ``data/cache/sec/insider/raw``),
keeps a compact table of open-market purchases and sales (codes P and S)
joined to the filing and the owner, and caches it as parquet.

The filing date is the date the filing became public; consumers must only
use a filing from the first session *after* that date.

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache" / "sec" / "insider"
RAW_DIR = CACHE_DIR / "raw"
PARSED_DIR = CACHE_DIR / "parsed"
LISTING_URL = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_ROOT = "https://www.sec.gov"
USER_AGENT = "stock-research-script admin@example.org"
MIN_INTERVAL = 0.15          # seconds between requests (< 8 per second)
KEEP_CODES = ("P", "S")      # open-market purchases and sales
PARSER_VERSION = 1

_last_request = [0.0]


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept-Encoding": "identity"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - network errors of any kind
            if attempt == retries - 1:
                raise
            logger.warning("GET %s failed (%s); retrying", url, exc)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def list_zip_urls() -> list[str]:
    """All quarterly zip URLs listed on the SEC page, oldest first."""
    html = _get(LISTING_URL).decode("utf-8", errors="replace")
    hrefs = sorted(set(re.findall(r'href="([^"]+_form345\.zip)"', html)), key=_quarter_key)
    return [h if h.startswith("http") else SEC_ROOT + h for h in hrefs]


def _quarter_key(url: str) -> str:
    m = re.search(r"(\d{4}q\d)", url)
    return m.group(1) if m else url


def download_all(refresh: bool = False) -> list[Path]:
    """Download every quarterly zip not cached yet (the newest quarter is
    re-downloaded when ``refresh``)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    urls = list_zip_urls()
    paths = []
    for i, url in enumerate(urls):
        path = RAW_DIR / f"{_quarter_key(url)}_form345.zip"
        newest = i == len(urls) - 1
        if not path.exists() or (refresh and newest):
            logger.info("downloading %s", url)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(_get(url))
            tmp.rename(path)
        paths.append(path)
    return paths


# ── parsing ──────────────────────────────────────────────────────────────────

def _read_tsv(zf: zipfile.ZipFile, table: str, cols: list[str]) -> pd.DataFrame:
    name = next(n for n in zf.namelist() if Path(n).name.upper() == f"{table}.TSV")
    with zf.open(name) as fh:
        text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        return pd.read_csv(text, sep="\t", dtype=str, usecols=lambda c: c in cols,
                           quoting=csv.QUOTE_NONE, on_bad_lines="skip", keep_default_na=False)


def _parse_date(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    miss = out.isna() & s.astype(str).str.len().gt(0)
    if miss.any():
        out[miss] = pd.to_datetime(s[miss], errors="coerce", format="mixed")
    return out


def relationship_flags(rel: pd.Series) -> pd.DataFrame:
    """Parse ``RPTOWNER_RELATIONSHIP`` (e.g. "Director,Officer",
    "TenPercentOwnerOther") into booleans."""
    r = rel.fillna("").astype(str)
    return pd.DataFrame({"is_director": r.str.contains("Director", regex=False),
                         "is_officer": r.str.contains("Officer", regex=False),
                         "is_ten_pct": r.str.contains("TenPercentOwner", regex=False),
                         "is_other": r.str.contains("Other", regex=False)}, index=rel.index)


def parse_tables(submission: pd.DataFrame, owners: pd.DataFrame,
                 trans: pd.DataFrame) -> pd.DataFrame:
    """Join the three raw tables into one row per (transaction, owner).

    Only open-market purchases and sales (codes in ``KEEP_CODES``) are kept.
    A filing with several reporting owners yields one row per owner.
    """
    sub = submission[["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                      "ISSUERTRADINGSYMBOL"]].copy()
    tr = trans[["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD",
                "TRANS_SHARES", "TRANS_PRICEPERSHARE"]].copy()
    tr = tr[tr["TRANS_CODE"].str.strip().isin(KEEP_CODES)]
    ow = owners[["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]].copy()
    df = tr.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(ow, on="ACCESSION_NUMBER", how="inner")
    flags = relationship_flags(df["RPTOWNER_RELATIONSHIP"])
    out = pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"].str.strip(),
        "filing_date": _parse_date(df["FILING_DATE"].str.strip()),
        "doc_type": df["DOCUMENT_TYPE"].str.strip(),
        "issuer_cik": pd.to_numeric(df["ISSUERCIK"], errors="coerce").astype("Int64"),
        "issuer_symbol": df["ISSUERTRADINGSYMBOL"].str.strip().str.upper(),
        "owner_cik": pd.to_numeric(df["RPTOWNERCIK"], errors="coerce").astype("Int64"),
        "trans_date": _parse_date(df["TRANS_DATE"].str.strip()),
        "trans_code": df["TRANS_CODE"].str.strip(),
        "acq_disp": df["TRANS_ACQUIRED_DISP_CD"].str.strip(),
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
    })
    out = pd.concat([out, flags.reset_index(drop=True).set_axis(out.index)], axis=1)
    return out.dropna(subset=["filing_date", "issuer_cik", "owner_cik"]).reset_index(drop=True)


def parse_zip(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one quarterly zip -> (transactions, per-form filing counts)."""
    with zipfile.ZipFile(path) as zf:
        sub = _read_tsv(zf, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE",
                                           "ISSUERCIK", "ISSUERTRADINGSYMBOL"])
        own = _read_tsv(zf, "REPORTINGOWNER", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        tr = _read_tsv(zf, "NONDERIV_TRANS", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE",
                                              "TRANS_ACQUIRED_DISP_CD", "TRANS_SHARES",
                                              "TRANS_PRICEPERSHARE"])
    counts = (sub.assign(year=_parse_date(sub["FILING_DATE"].str.strip()).dt.year)
              .groupby(["year", "DOCUMENT_TYPE"]).size().rename("filings").reset_index()
              .rename(columns={"DOCUMENT_TYPE": "doc_type"}))
    counts["quarter_file"] = path.name
    return parse_tables(sub, own, tr), counts


def load_insider_transactions(refresh: bool = False, download: bool = True) -> pd.DataFrame:
    """All parsed P/S transactions, 2006 onward (cached per quarter)."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    zips = download_all(refresh=refresh) if download else sorted(RAW_DIR.glob("*_form345.zip"))
    frames = []
    for z in zips:
        out = PARSED_DIR / f"{z.stem}_v{PARSER_VERSION}.parquet"
        cnt = PARSED_DIR / f"{z.stem}_v{PARSER_VERSION}_counts.parquet"
        if not out.exists() or not cnt.exists() or out.stat().st_mtime < z.stat().st_mtime:
            logger.info("parsing %s", z.name)
            tx, counts = parse_zip(z)
            tx.to_parquet(out, index=False)
            counts.to_parquet(cnt, index=False)
        frames.append(pd.read_parquet(out))
    if not frames:
        raise FileNotFoundError(f"No insider data under {RAW_DIR}")
    return pd.concat(frames, ignore_index=True)


def filing_counts() -> pd.DataFrame:
    """Filings per year and form type across the cached quarters."""
    files = sorted(PARSED_DIR.glob(f"*_v{PARSER_VERSION}_counts.parquet"))
    if not files:
        return pd.DataFrame(columns=["year", "doc_type", "filings"])
    c = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return c.groupby(["year", "doc_type"], as_index=False)["filings"].sum()


# ── CIK -> ticker ────────────────────────────────────────────────────────────

def normalize_ticker(t: str) -> str:
    """Class-share tickers in yfinance style: BRK.B / BRK/B -> BRK-B."""
    return re.sub(r"[./ ]+", "-", str(t).strip().upper())


def load_cik_tickers(refresh: bool = False) -> pd.DataFrame:
    """SEC's current CIK -> ticker list (``cik``, ``ticker``, ``rank``;
    rank 0 is the SEC's first-listed ticker for that CIK)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "company_tickers.json"
    if refresh or not path.exists():
        path.write_bytes(_get(TICKERS_URL))
    raw = json.loads(path.read_text())
    rows = [(int(v["cik_str"]), normalize_ticker(v["ticker"])) for v in raw.values()]
    df = pd.DataFrame(rows, columns=["cik", "ticker"])
    df["rank"] = df.groupby("cik").cumcount()
    return df


def map_issuers(tx: pd.DataFrame, cik_tickers: pd.DataFrame, allowed: set[str]) -> pd.Series:
    """One ticker (or NA) per row of ``tx``, restricted to ``allowed``.

    The CIK's current tickers (SEC list) come first. Among several, the one
    equal to the filing's own trading symbol wins, else the SEC's first.
    The filing's symbol is used as a fallback only when the CIK is not in
    the SEC list and no other CIK currently owns that ticker, so an old
    delisted company never borrows a current company's symbol.
    """
    ct = cik_tickers[cik_tickers["ticker"].isin(allowed)].sort_values(["cik", "rank"])
    by_cik = ct.groupby("cik")["ticker"].apply(list).to_dict()
    known_ciks = set(cik_tickers["cik"])
    owned = set(cik_tickers["ticker"])
    keys = tx[["issuer_cik", "issuer_symbol"]].drop_duplicates()
    out = {}
    for cik, sym in keys.itertuples(index=False):
        cik = int(cik)
        s = normalize_ticker(sym) if isinstance(sym, str) and sym else ""
        cands = by_cik.get(cik, [])
        if cands:
            out[(cik, sym)] = s if s in cands else cands[0]
        elif cik not in known_ciks and s in allowed and s not in owned:
            out[(cik, sym)] = s
    idx = pd.MultiIndex.from_frame(tx[["issuer_cik", "issuer_symbol"]].astype({"issuer_cik": "int64"}))
    mapped = pd.Series([out.get(k) for k in idx], index=tx.index, dtype=object)
    return mapped
