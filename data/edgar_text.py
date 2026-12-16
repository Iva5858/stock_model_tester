"""Text of 8-K filings from SEC EDGAR, reduced to what the v10 ``cfo_departure``
rule needs (pre-registered suite v10, trial 214).

For each requested 8-K / 8-K/A the **primary document** is downloaded from
``https://www.sec.gov/Archives/edgar/data/<cik>/<accession without dashes>/<primaryDocument>``
(``primaryDocument`` comes from the cached submissions JSON of
``data.sec_filings``), its HTML is stripped (``strip_html``) and only a compact
result is cached: the ~600-character windows around every "chief financial
officer" / "principal financial officer" match (overlapping windows merged).
Each window holds its phrase with at least ``WINDOW_HALF`` > ``CFO_DISTANCE`` +
the longest stem characters on either side, so ``is_cfo_departure`` gives the
same answer on the cached windows as on the whole text.

Cache: ``data/cache/sec/edgar_docs/cfo_8k_<n>.parquet``, one file per batch
(resumable: accessions already cached are never fetched again). Columns:
accessionNumber, cik, url, status ("ok" or "missing" = HTTP 404), n_chars
(stripped text length), windows (list of str).

Requests use the generic User-Agent of ``data/_http.py`` at <= 8 a second with
retries (``data.sec_filings._get``).

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import html
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .sec_filings import CACHE_DIR as FILINGS_DIR
from .sec_filings import _get

logger = logging.getLogger(__name__)

DOCS_DIR = Path(__file__).parent / "cache" / "sec" / "edgar_docs"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
CACHE_PREFIX = "cfo_8k_"
CACHE_COLUMNS = ["accessionNumber", "cik", "url", "status", "n_chars", "windows"]

FETCH_THREADS = 6
DOC_RETRIES = 2

# trial 214 (pre-registered): phrase within 200 characters of a departure stem
CFO_PHRASE = re.compile(r"(?:chief|principal) financial officer", re.IGNORECASE)
CFO_STEMS = ("resign", "terminat", "depart", "step down", "stepping down", "will leave", "retire")
#: a stem starts a word ("terminat" matches "termination", not "determination")
STEM_RE = re.compile(r"\b(?:" + "|".join("depart(?!ment)" if s == "depart" else re.escape(s) for s in CFO_STEMS)
                     + ")", re.IGNORECASE)   # "depart" must not match "department" (v10 deviation)
CFO_DISTANCE = 200
#: the item 5.02 caption ("Departure of Directors or Certain Officers; ...", before
#: 2006 "... or Principal Officers") is in every 5.02 filing, appointment-only ones
#: included; it is masked so its "Departure" never counts as a stem
CAPTION_RE = re.compile(r"departure\s+of\s+directors?\s+or\s+(?:certain|principal)\s+officers?",
                        re.IGNORECASE)
WINDOW_HALF = 290

_SCRIPT = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def strip_html(raw: str) -> str:
    """Plain text of an HTML (or text) filing: scripts, styles, comments and
    tags removed, entities decoded, every run of whitespace (incl. &nbsp;) one space."""
    s = _COMMENT.sub(" ", _SCRIPT.sub(" ", raw))
    s = html.unescape(_TAG.sub(" ", s))
    return _SPACE.sub(" ", s.replace("\xa0", " ")).strip()


def cfo_stems(text: str) -> set[str]:
    """Departure stems (lower case) within ``CFO_DISTANCE`` characters of a CFO
    phrase: the gap between the two matches is at most 200 characters. The
    item 5.02 caption is masked first (same length, so distances are kept)."""
    text = CAPTION_RE.sub(lambda m: "_" * len(m.group(0)), text)
    phrases = [m.span() for m in CFO_PHRASE.finditer(text)]
    if not phrases:
        return set()
    out = set()
    for m in STEM_RE.finditer(text):
        s, e = m.span()
        if any(e >= ps - CFO_DISTANCE and s <= pe + CFO_DISTANCE for ps, pe in phrases):
            out.add(m.group(0).lower())
    return out


def is_cfo_departure(text: str) -> bool:
    """Trial 214 event: a CFO phrase within 200 characters of a departure stem.
    An appointment-only filing has no such stem outside the item caption and
    is not an event; a retirement ("retire" alone) counts."""
    return bool(cfo_stems(text))


def cfo_windows(text: str, half: int = WINDOW_HALF) -> list[str]:
    """Text windows of ``half`` characters either side of every CFO phrase,
    overlapping ones merged."""
    spans: list[list[int]] = []
    for m in CFO_PHRASE.finditer(text):
        s, e = max(0, m.start() - half), min(len(text), m.end() + half)
        if spans and s <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    return [text[s:e] for s, e in spans]


def doc_url(cik: int, accession: str, primary: str) -> str:
    return ARCHIVE_URL.format(cik=int(cik), acc=str(accession).replace("-", ""), doc=primary)


# ── primary documents and the cache ──────────────────────────────────────────

def primary_documents(cik: int, cache_dir: Path | str = FILINGS_DIR) -> dict[str, str]:
    """accessionNumber -> primaryDocument of one CIK, from its cached
    submissions JSON (main page plus older pages); empty if not cached."""
    jdir = Path(cache_dir) / "json"
    main = jdir / f"CIK{int(cik):010d}.json"
    if not main.exists():
        return {}
    d = json.loads(main.read_text())
    blocks = [d.get("filings", {}).get("recent", {})]
    for f in d.get("filings", {}).get("files", []):
        page = jdir / f["name"]
        if page.exists():
            blocks.append(json.loads(page.read_text()))
    out: dict[str, str] = {}
    for b in blocks:
        for acc, doc in zip(b.get("accessionNumber", []), b.get("primaryDocument", [])):
            if doc:
                out.setdefault(acc, doc)
    return out


def load_cached(docs_dir: Path | str = DOCS_DIR) -> pd.DataFrame:
    files = sorted(Path(docs_dir).glob(f"{CACHE_PREFIX}*.parquet"))
    if not files:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) \
        .drop_duplicates("accessionNumber", keep="last").reset_index(drop=True)


def submission_document(raw: str, filename: str) -> str:
    """The ``<DOCUMENT>`` named ``filename`` inside a full submission text file
    (the first document when none matches)."""
    docs = re.findall(r"<DOCUMENT>(.*?)</DOCUMENT>", raw, flags=re.DOTALL)
    for d in docs:
        m = re.search(r"<FILENAME>\s*([^\s<]+)", d)
        if m and m.group(1).strip().lower() == filename.lower():
            return d
    return docs[0] if docs else raw


def _fetch_one(cik: int, acc: str, primary: str) -> dict | None:
    """Download and reduce one primary document. Some documents answer HTTP
    502/504 persistently; those are taken from the full submission text file
    (``<accession>.txt``) instead."""
    url = doc_url(cik, acc, primary)
    try:
        r = _get(url, retries=DOC_RETRIES)
        raw = r.content.decode(r.encoding or "utf-8", errors="replace")
    except FileNotFoundError:
        return {"accessionNumber": acc, "cik": int(cik), "url": url, "status": "missing",
                "n_chars": 0, "windows": []}
    except RuntimeError:
        url = doc_url(cik, acc, f"{acc}.txt")
        try:
            r = _get(url, retries=DOC_RETRIES)
        except (FileNotFoundError, RuntimeError) as exc:
            logger.warning("no text for %s: %s", acc, exc)
            return None
        raw = submission_document(r.content.decode(r.encoding or "utf-8", errors="replace"), primary)
    text = strip_html(raw)
    return {"accessionNumber": acc, "cik": int(cik), "url": url, "status": "ok",
            "n_chars": len(text), "windows": cfo_windows(text)}


def _write_batch(rows: list[dict], docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(docs_dir.glob(f"{CACHE_PREFIX}*.parquet")))
    pd.DataFrame(rows, columns=CACHE_COLUMNS).to_parquet(docs_dir / f"{CACHE_PREFIX}{n:05d}.parquet")


def load_cfo_texts(filings: pd.DataFrame, download: bool = True, batch: int = 200,
                   docs_dir: Path | str = DOCS_DIR, filings_dir: Path | str = FILINGS_DIR) -> pd.DataFrame:
    """Cached CFO windows of ``filings`` (columns cik, accessionNumber), fetching
    the missing ones first when ``download``. Adds ``cfo_departure`` and
    ``stems`` (sorted, comma-separated) computed from the windows. Filings with
    no primary document in the submissions JSON or not fetched are absent."""
    docs_dir = Path(docs_dir)
    cached = load_cached(docs_dir)
    want = filings.drop_duplicates("accessionNumber")
    todo = want[~want["accessionNumber"].isin(set(cached["accessionNumber"]))]
    if download and len(todo):
        jobs, no_doc = [], 0
        for cik, g in todo.groupby("cik"):
            docs = primary_documents(int(cik), filings_dir)
            for acc in g["accessionNumber"]:
                if acc in docs:
                    jobs.append((int(cik), acc, docs[acc]))
                else:
                    no_doc += 1
        if no_doc:
            logger.warning("%d filings have no primaryDocument in the submissions JSON", no_doc)
        logger.info("Fetching %d 8-K primary documents from EDGAR", len(jobs))
        # a few threads hide the latency; ``_get`` still caps the rate at 8 requests a second
        rows, done = [], 0
        with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
            for fut in as_completed([pool.submit(_fetch_one, *a) for a in jobs]):
                done += 1
                if fut.result() is not None:
                    rows.append(fut.result())
                if len(rows) >= batch or done == len(jobs):
                    if rows:
                        _write_batch(rows, docs_dir)
                    rows = []
                    logger.info("fetched %d/%d documents", done, len(jobs))
        cached = load_cached(docs_dir)
    out = cached[cached["accessionNumber"].isin(set(want["accessionNumber"]))].copy()
    stems = out["windows"].apply(lambda ws: sorted(set().union(*[cfo_stems(w) for w in ws])))
    out["stems"] = stems.apply(",".join)
    out["cfo_departure"] = stems.apply(bool)
    return out.reset_index(drop=True)
