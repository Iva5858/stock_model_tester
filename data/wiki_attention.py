"""English Wikipedia daily pageviews for S&P 500 (point-in-time) tickers.

Used by the ``wiki_attention`` signal provider (pre-registration v10,
trial 217, ``docs/research/PREREGISTRATION_v10.md`` section D).

Ticker -> article mapping
  1. Wikidata SPARQL (``https://query.wikidata.org/sparql``): every item
     listed on NYSE (Q13677) or Nasdaq (Q82059) via ``P414`` with a ticker
     (``P249``) qualifier on that statement, plus items with a direct
     ``P249`` and a ``P414`` on NYSE/Nasdaq; each with its English Wikipedia
     sitelink. Two whole-exchange queries instead of per-ticker batches.
  2. Sanity filter: a candidate is kept only when its article title is
     similar to one of the company's reference names (token Jaccard, or one
     compact name containing the other). Reference names come from today's
     snapshot in ``data/universes`` and, for every ticker (removed members
     have no name there), the EDGAR submissions cache (current and former
     names of every CIK that used the ticker). Reused tickers whose
     candidates all fail are dropped, never guessed.
  3. Fallback for tickers with no surviving candidate: the Wikipedia search
     API on the primary company name; the top hit only, kept when its
     Wikidata item looks like a company (``P414``/``P946``/``P452`` or a
     company class in ``P31``) and its title equals a reference name
     (compact form; stricter than step 2).
  4. Redirects: titles are resolved to today's title. Pageviews of old
     titles that now redirect are not added (known limitation, logged).

Pageviews: Wikimedia REST API ``per-article/en.wikipedia/all-access/user``
daily, from 2015-07-01 (the API's first day) to yesterday UTC. Days with
zero views are absent from the API answer and stay absent here.

Cache (``data/cache/wiki/``):
  * ``mapping.parquet``    ticker, article, item, source, similarity, ref_name
  * ``pageviews.parquet``  article, date, views (one file, all articles)
  * ``fetched.json``       article -> last day fetched (resumable)

Point in time: views of UTC day *d* are usable from session *d+1*; the
provider applies that lag.

User-Agent: Wikimedia refuses the ``example.org`` contact of
``_http.USER_AGENT`` (HTTP 403 "give a real contact address"), so this
module sends only its generic client name (``stock-research-script/1.0``),
which they accept. No personal details are sent.

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, unquote

import pandas as pd

from ._http import USER_AGENT as _BASE_UA
from .universe import latest_snapshot, pit_membership_intervals

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache" / "wiki"
SEC_FILINGS_DIR = Path(__file__).parent / "cache" / "sec" / "filings"
USER_AGENT = _BASE_UA.split()[0] + "/1.0"

SPARQL_URL = "https://query.wikidata.org/sparql"
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
PAGEVIEWS_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                 "all-access/user/{title}/daily/{start}/{end}")
FIRST_DAY = pd.Timestamp("2015-07-01")
EXCHANGES = {"Q13677": "NYSE", "Q82059": "Nasdaq"}
#: Wikidata classes accepted as "company" for search fallbacks
COMPANY_CLASSES = {"Q4830453", "Q891723", "Q783794", "Q6881511", "Q167037", "Q163740",
                   "Q22687", "Q1589009", "Q658255", "Q2005696", "Q1631111", "Q219577"}
COMPANY_PROPS = ("P414", "P946", "P452")
MIN_SIMILARITY = 0.3
SEARCH_MIN_SIMILARITY = 1.0
RECHECK_DAYS = 3       # re-fetch the last days of a series (late corrections)

SPARQL_QUALIFIER = """SELECT ?item ?ticker ?exch ?start ?end ?article WHERE {
VALUES ?exch { wd:Q13677 wd:Q82059 }
?item p:P414 ?st . ?st ps:P414 ?exch ; pq:P249 ?ticker .
OPTIONAL { ?st pq:P580 ?start } OPTIONAL { ?st pq:P582 ?end }
?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
}"""
SPARQL_DIRECT = """SELECT ?item ?ticker ?exch ?article WHERE {
VALUES ?exch { wd:Q13677 wd:Q82059 }
?item wdt:P414 ?exch ; wdt:P249 ?ticker .
?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
}"""

_STOP = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "the", "ltd",
         "limited", "plc", "llc", "lp", "group", "holdings", "holding", "class", "de", "nv", "sa",
         "ag", "and", "of", "trust", "a", "b", "c", "del", "com"}

_lock = threading.Lock()
_last = [0.0]


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def normalize_ticker(sym: str) -> str:
    """Wikidata ticker -> panel (Yahoo) form: ``BRK.B``/``BRK/B``/``BRK B`` -> ``BRK-B``."""
    s = str(sym).strip().upper()
    for ch in (".", "/", " "):
        s = s.replace(ch, "-")
    return s


def title_from_url(url: str) -> str:
    """``https://en.wikipedia.org/wiki/AT%26T`` -> ``AT&T`` (spaces, not underscores)."""
    return unquote(url.rsplit("/wiki/", 1)[-1]).replace("_", " ")


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)          # "(Class A)", "(company)"
    return s.replace("'", "").replace("&", " and ")


def raw_overlap(a: str, b: str) -> float:
    """Jaccard overlap of all words, legal suffixes included (a tie-breaker:
    ``American Airlines Group Inc.`` is closer to ``American Airlines Group``
    than to ``American Airlines``)."""
    ta = {t for t in re.split(r"[^a-z0-9]+", _fold(a)) if t}
    tb = {t for t in re.split(r"[^a-z0-9]+", _fold(b)) if t}
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def name_tokens(name: str) -> set[str]:
    """Significant lower-case tokens of a company name or article title."""
    return {t for t in re.split(r"[^a-z0-9]+", _fold(name)) if t and t not in _STOP}


def compact(name: str) -> str:
    """Name with legal suffixes and punctuation removed, letters only: ``AT&T Inc.`` -> ``att``."""
    words = [t for t in re.split(r"[^a-z0-9]+", _fold(name).replace(" and ", " ")) if t]
    return "".join(t for t in words if t not in _STOP)


def initials(name: str) -> str:
    """First letters of the words of a name, legal suffixes dropped: ``Advanced Micro Devices`` -> ``amd``."""
    words = [t for t in re.split(r"[^a-z0-9]+", _fold(name).replace(" and ", " ")) if t]
    return "".join(t[0] for t in words if t not in _STOP)


def name_similarity(a: str, b: str) -> float:
    """1.0 for equal compact names, 0.8 when one contains the other (at least
    3 letters each), 0.6 when one is the acronym of the other (``AMD`` for
    Advanced Micro Devices), else the Jaccard overlap of significant tokens."""
    ca, cb = compact(a), compact(b)
    if ca and ca == cb:
        return 1.0
    if len(ca) >= 3 and len(cb) >= 3 and (ca in cb or cb in ca):
        return 0.8
    ta, tb = name_tokens(a), name_tokens(b)
    jac = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    ia, ib = initials(a), initials(b)
    if (len(ca) >= 2 and ca == ib and len(tb) >= 2) or (len(cb) >= 2 and cb == ia and len(ta) >= 2):
        return max(jac, 0.6)
    return jac


def candidate_similarity(article: str, ticker: str, names: list[str]) -> tuple[float, str]:
    """Best similarity of ``article`` to a ticker's reference names, which are
    in priority order (each later name costs 0.01, so the primary name wins
    ties); an article whose compact title is the ticker itself scores 0.6."""
    best = max(((name_similarity(article, n) - 0.01 * i, n) for i, n in enumerate(names)),
               key=lambda x: x[0])
    if compact(article) == ticker.lower().replace("-", "") and best[0] < 0.6:
        best = (0.6, ticker)
    return best


def parse_sparql(payload: dict, source: str) -> pd.DataFrame:
    """SPARQL JSON -> ticker, item, exchange, start, end, article, source."""
    rows = []
    for b in payload.get("results", {}).get("bindings", []):
        v = {k: x.get("value") for k, x in b.items()}
        if "ticker" not in v or "article" not in v:
            continue
        rows.append({"ticker": normalize_ticker(v["ticker"]),
                     "item": v.get("item", "").rsplit("/", 1)[-1],
                     "exchange": EXCHANGES.get(v.get("exch", "").rsplit("/", 1)[-1], ""),
                     "start": v.get("start"), "end": v.get("end"),
                     "article": title_from_url(v["article"]), "source": source})
    cols = ["ticker", "item", "exchange", "start", "end", "article", "source"]
    return pd.DataFrame(rows, columns=cols)


def choose_articles(cands: pd.DataFrame, ref_names: dict[str, list[str]],
                    min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    """One article per ticker from the Wikidata candidates, or none.

    Each candidate's similarity is ``candidate_similarity`` of its article
    title to the ticker's reference names (priority ordered). The best one is
    kept if it reaches ``min_similarity``. Equal similarities are split by
    ``raw_overlap`` with the matched name, then by a listing without an end
    date, then the qualifier source. A tie between different articles
    that this cannot break is dropped as doubtful, as is a ticker without
    any reference name.
    """
    out = []
    for t, g in cands.groupby("ticker", sort=True):
        names = ref_names.get(t) or []
        if not names:
            continue
        g = g.copy()
        best = [candidate_similarity(a, t, names) for a in g["article"]]
        g["similarity"] = [b[0] for b in best]
        g["ref_name"] = [b[1] for b in best]
        g["raw"] = [raw_overlap(a, b[1]) for a, b in zip(g["article"], best)]
        g["current"] = g["end"].isna().groupby(g["article"]).transform("max")
        g["is_q"] = g["source"].eq("wikidata_qualifier")
        g = g[g["similarity"] >= min_similarity]
        if g.empty:
            continue
        g = g.sort_values(["similarity", "raw", "current", "is_q", "article"],
                          ascending=[False, False, False, False, True])
        top = g.iloc[0]
        rivals = g[(g["similarity"] == top["similarity"]) & (g["raw"] == top["raw"])
                   & (g["current"] == top["current"])
                   & (g["is_q"] == top["is_q"]) & (g["article"] != top["article"])]
        if len(rivals):
            logger.info("wiki mapping: %s ambiguous (%s vs %s), dropped", t, top["article"],
                        list(rivals["article"]))
            continue
        out.append({"ticker": t, "article": top["article"], "item": top["item"],
                    "source": top["source"], "similarity": float(top["similarity"]),
                    "ref_name": top["ref_name"]})
    return pd.DataFrame(out, columns=["ticker", "article", "item", "source", "similarity", "ref_name"])


def parse_search(payload: dict) -> tuple[str, str] | None:
    """Wikipedia ``generator=search`` answer -> (title, wikidata item) of the top hit."""
    pages = (payload.get("query") or {}).get("pages") or {}
    if isinstance(pages, dict):
        pages = list(pages.values())
    pages = [p for p in pages if "missing" not in p]
    if not pages:
        return None
    top = min(pages, key=lambda p: p.get("index", 0))
    return top["title"], (top.get("pageprops") or {}).get("wikibase_item", "")


def is_company_entity(entity: dict) -> bool:
    """Does a Wikidata entity (``wbgetentities`` JSON) look like a company?"""
    claims = entity.get("claims") or {}
    if any(p in claims for p in COMPANY_PROPS):
        return True
    for c in claims.get("P31", []):
        val = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
        if val.get("id") in COMPANY_CLASSES:
            return True
    return False


def parse_redirects(payload: dict) -> dict[str, str]:
    """``action=query&redirects=1`` answer -> {requested title: today's title}."""
    q = payload.get("query") or {}
    hop = {}
    for key in ("normalized", "redirects"):
        for r in q.get(key, []):
            hop[r["from"]] = r["to"]
    out = {}
    for start in hop:
        t, seen = start, set()
        while t in hop and t not in seen:
            seen.add(t)
            t = hop[t]
        out[start] = t
    return out


def parse_pageviews(payload: dict) -> pd.DataFrame:
    """REST pageviews answer -> date, views (days with zero views are absent)."""
    items = payload.get("items") or []
    if not items:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "views": pd.Series(dtype="int64")})
    df = pd.DataFrame({"date": pd.to_datetime([str(i["timestamp"])[:8] for i in items], format="%Y%m%d"),
                       "views": [int(i["views"]) for i in items]})
    return df.groupby("date", as_index=False)["views"].sum()


def pageviews_url(title: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    return PAGEVIEWS_URL.format(title=quote(title.replace(" ", "_"), safe=""),
                                start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))


# ── reference names ──────────────────────────────────────────────────────────

def universe_tickers() -> set[str]:
    """Every ticker ever in the S&P 500 history file or today's snapshot."""
    snap = pd.read_csv(latest_snapshot())
    return set(pit_membership_intervals()["ticker"]) | {normalize_ticker(t) for t in snap["ticker"]}


def reference_names(sec_dir: Path | str = SEC_FILINGS_DIR) -> dict[str, list[str]]:
    """ticker -> company names in priority order: today's snapshot name, then
    the EDGAR names (current, then former, newest first) of every CIK the
    filings cache matched to the ticker, CIKs with the most filings during
    the ticker's S&P 500 membership first (the member, not a later reuser)."""
    names: dict[str, list[str]] = {}

    def add(t, n):
        lst = names.setdefault(t, [])
        if n and n not in lst:
            lst.append(str(n))

    snap = pd.read_csv(latest_snapshot())
    for t, n in zip(snap["ticker"], snap["name"]):
        add(normalize_ticker(t), n)
    sec_dir = Path(sec_dir)
    fa = sec_dir / "filings_all.parquet"
    if not fa.exists():
        return names
    f = pd.read_parquet(fa, columns=["ticker", "cik", "filingDate"])
    f["filingDate"] = pd.to_datetime(f["filingDate"])
    iv = pit_membership_intervals()
    iv["end"] = iv["end"].fillna(pd.Timestamp("2100-01-01"))
    m = f.merge(iv, on="ticker", how="left")
    m["inside"] = (m["filingDate"] >= m["start"]) & (m["filingDate"] < m["end"])
    rank = (m.groupby(["ticker", "cik"])["inside"].sum().rename("n").reset_index()
            .sort_values(["ticker", "n", "cik"], ascending=[True, False, True]))
    for t, cik in zip(rank["ticker"], rank["cik"]):
        p = sec_dir / "json" / f"CIK{int(cik):010d}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        former = sorted(d.get("formerNames") or [], key=lambda x: str(x.get("to", "")), reverse=True)
        for n in [d.get("name")] + [x.get("name") for x in former]:
            add(normalize_ticker(t), n)
    return names


# ── network ──────────────────────────────────────────────────────────────────

def _get_json(url: str, params: dict | None = None, rps: float = 1.0, retries: int = 10,
              accept: str = "application/json") -> dict | None:
    """GET JSON at most ``rps`` requests a second; ``None`` on HTTP 404.

    HTTP 429 (Wikimedia throttles clients without a contact address hard)
    waits the ``Retry-After`` seconds, at least an exponential backoff.
    """
    import requests

    for attempt in range(retries):
        with _lock:
            wait = 1.0 / rps - (time.monotonic() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=120,
                             headers={"User-Agent": USER_AGENT, "Accept": accept})
        except requests.RequestException as exc:
            logger.warning("wiki request failed (%s): %s", url, exc)
            time.sleep(2 ** (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        logger.warning("wiki %s -> HTTP %s, retrying", url, r.status_code)
        try:
            after = float(r.headers.get("Retry-After", 0))
        except ValueError:
            after = 0.0
        time.sleep(min(120.0, max(after, 2.0 ** (attempt + 1))))
    raise RuntimeError(f"wiki request kept failing: {url}")


def wikidata_candidates() -> pd.DataFrame:
    """All NYSE/Nasdaq tickers with an English article, from two SPARQL queries."""
    frames = []
    for q, src in ((SPARQL_QUALIFIER, "wikidata_qualifier"), (SPARQL_DIRECT, "wikidata_direct")):
        payload = _get_json(SPARQL_URL, {"query": q}, rps=1.0, accept="application/sparql-results+json")
        frames.append(parse_sparql(payload or {}, src))
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def accept_search_hit(title: str, names: list[str], entity: dict) -> tuple[float, str] | None:
    """(similarity, matched name) if a search hit is kept, else ``None``.

    Stricter than the Wikidata path, because a search hit was not found
    through the ticker: the entity must look like a company and the title's
    compact name must equal one reference name's (similarity 1.0), so
    "FedEx" for FedEx Freight or "Federal Home Loan Banks" for Freddie Mac
    are dropped.
    """
    if not is_company_entity(entity):
        return None
    for n in names:
        if name_similarity(title, n) >= SEARCH_MIN_SIMILARITY:
            return 1.0, n
    return None


def search_fallback(names: list[str]) -> dict | None:
    """Top Wikipedia search hit for the primary reference name, if ``accept_search_hit``."""
    if not names:
        return None
    hit = parse_search(_get_json(WIKI_API, {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": names[0],
        "gsrlimit": 1, "gsrnamespace": 0, "prop": "pageprops", "ppprop": "wikibase_item",
        "redirects": 1}) or {})
    if hit is None or not hit[1]:
        return None
    title, item = hit
    ent = (_get_json(WIKIDATA_API, {"action": "wbgetentities", "ids": item, "props": "claims",
                                    "format": "json"}) or {}).get("entities", {}).get(item, {})
    ok = accept_search_hit(title, names, ent)
    if ok is None:
        return None
    return {"article": title, "item": item, "source": "search", "similarity": ok[0], "ref_name": ok[1]}


def resolve_titles(titles: list[str]) -> dict[str, str]:
    """{title: today's title} after normalisation and redirects (50 per request)."""
    out = {}
    titles = sorted(set(titles))
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        hop = parse_redirects(_get_json(WIKI_API, {"action": "query", "format": "json",
                                                   "titles": "|".join(chunk), "redirects": 1}) or {})
        out.update({t: hop.get(t, t) for t in chunk})
    return out


def build_mapping(tickers: list[str] | None = None, refresh: bool = False,
                  cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """ticker -> today's article title (cached in ``mapping.parquet``)."""
    cache_dir = Path(cache_dir)
    path = cache_dir / "mapping.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tickers = sorted(universe_tickers() if tickers is None else set(tickers))
    names = reference_names()
    cands = wikidata_candidates()
    cands = cands[cands["ticker"].isin(tickers)]
    mapping = choose_articles(cands, names)
    missing = [t for t in tickers if t not in set(mapping["ticker"])]
    fallback = []
    for i, t in enumerate(missing, 1):
        logger.info("wiki search fallback %d/%d: %s", i, len(missing), t)
        hit = search_fallback(names.get(t, []))
        if hit:
            fallback.append({"ticker": t, **hit})
    logger.info("wiki mapping: %d from Wikidata, %d search fallbacks, %d unmapped",
                len(mapping), len(fallback), len(missing) - len(fallback))
    mapping = pd.concat([mapping, pd.DataFrame(fallback, columns=mapping.columns)], ignore_index=True)
    resolved = resolve_titles(list(mapping["article"]))
    mapping["wikidata_title"] = mapping["article"]
    mapping["article"] = mapping["article"].map(resolved)
    mapping = mapping.sort_values("ticker").reset_index(drop=True)
    mapping.to_parquet(path, index=False)
    return mapping


def load_mapping(cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    path = Path(cache_dir) / "mapping.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["ticker", "article"])


def load_pageviews(cache_dir: Path | str = CACHE_DIR) -> pd.DataFrame:
    """article, date, views (long format)."""
    path = Path(cache_dir) / "pageviews.parquet"
    if not path.exists():
        return pd.DataFrame({"article": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                             "views": pd.Series(dtype="int64")})
    return pd.read_parquet(path)


def _flush(cache_dir: Path, store: pd.DataFrame, new: list[pd.DataFrame], fetched: dict) -> pd.DataFrame:
    if new:
        add = pd.concat(new, ignore_index=True)
        keys = set(zip(add["article"], add["date"]))
        if len(store):
            store = store[[k not in keys for k in zip(store["article"], store["date"])]]
        store = pd.concat([store, add], ignore_index=True).sort_values(["article", "date"])
        store["views"] = store["views"].astype("int64")
        store = store.reset_index(drop=True)
        store.to_parquet(cache_dir / "pageviews.parquet", index=False)
    (cache_dir / "fetched.json").write_text(json.dumps(fetched, indent=0, sort_keys=True))
    return store


def download(articles: list[str] | None = None, end: str | pd.Timestamp | None = None,
             cache_dir: Path | str = CACHE_DIR, rps: float = 1.0, flush_every: int = 25) -> pd.DataFrame:
    """Fetch (resumably) the daily user pageviews of every mapped article.

    Each article is fetched from the day after its last fetched day (minus
    ``RECHECK_DAYS``) to ``end`` (default: yesterday UTC). Returns the store.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if articles is None:
        articles = sorted(set(load_mapping(cache_dir)["article"].dropna()))
    yesterday = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    end = min(pd.Timestamp(end), yesterday) if end is not None else yesterday
    fp = cache_dir / "fetched.json"
    fetched = json.loads(fp.read_text()) if fp.exists() else {}
    store = load_pageviews(cache_dir)
    new: list[pd.DataFrame] = []
    todo = [a for a in articles if a not in fetched or pd.Timestamp(fetched[a]) < end]
    logger.info("wiki pageviews: %d of %d articles to fetch", len(todo), len(articles))
    for i, a in enumerate(todo, 1):
        start = FIRST_DAY
        if a in fetched:
            start = max(FIRST_DAY, pd.Timestamp(fetched[a]) - pd.Timedelta(days=RECHECK_DAYS))
        df = parse_pageviews(_get_json(pageviews_url(a, start, end), rps=rps) or {})
        if len(df):
            df.insert(0, "article", a)
            new.append(df)
        fetched[a] = end.strftime("%Y-%m-%d")
        if i % flush_every == 0:
            store = _flush(cache_dir, store, new, fetched)
            new = []
            logger.info("wiki pageviews %d/%d", i, len(todo))
    return _flush(cache_dir, store, new, fetched)
