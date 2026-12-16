"""Point-in-time annual fundamentals from SEC XBRL company facts (2009+).

Source: ``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json``,
one JSON per company with every XBRL fact it ever filed. Each fact carries
the accession number (``accn``) and the date the filing reached EDGAR
(``filed``), so values can be used strictly from the day they became public.

What is extracted
-----------------
For every annual report (form ``10-K`` or ``10-K/A`` with ``fp == "FY"``) one
row per filing ("record") with the fiscal-period values *as reported in that
filing*:

========================  ====================================================
field                     XBRL tags (first match / rule)
========================  ====================================================
revenue (+ prior year)    largest current-year value among Revenues,
                          RevenueFromContractWithCustomerExcludingAssessedTax,
                          SalesRevenueNet, RevenueFromContractWithCustomer-
                          IncludingAssessedTax, SalesRevenueGoodsNet (the
                          largest, so a segment-level tag never wins over the
                          total); the prior year comes from the same tag
cost_of_revenue           CostOfRevenue, CostOfGoodsAndServicesSold,
                          CostOfGoodsSold
gross_profit              GrossProfit if reported, else revenue − cost
net_income                NetIncomeLoss, else
                          NetIncomeLossAvailableToCommonStockholdersBasic
cfo                       NetCashProvidedByUsedInOperatingActivities, else the
                          ...ContinuingOperations variant
assets (+ prior year)     Assets
equity                    StockholdersEquity, else StockholdersEquityIncluding-
                          PortionAttributableToNoncontrollingInterest
shares, shares_date       dei:EntityCommonStockSharesOutstanding (cover page;
                          classes summed), else us-gaap
                          CommonStockSharesOutstanding at period end
========================  ====================================================

Deeper accounting items (pre-registration v9, section C)
-------------------------------------------------------
``extract_accounting_records`` returns the same rows plus these columns, each
picked for the filing's own fiscal period end:

========================  ====================================================
operating_income          OperatingIncomeLoss (annual flow)
rd                        the larger of ResearchAndDevelopmentExpense and
                          ResearchAndDevelopmentExpenseExcludingAcquired-
                          InProcessCost (annual flow; some filers put only
                          acquired in-process R&D under the first tag)
receivables               AccountsReceivableNetCurrent
inventory                 InventoryNet
payables                  AccountsPayableCurrent
assets_current            AssetsCurrent
liabilities_current       LiabilitiesCurrent
lt_debt                   LongTermDebtNoncurrent
========================  ====================================================

They are cached in their own file (``accounting_annual.parquet``) so the v4
cache and everything built on it stay exactly as they were.

Flow items must cover ~one year (300–400 days) and end within 10 days of the
filing's fiscal period end; this drops quarterly sub-periods that 10-Ks
sometimes tag with ``fp == "FY"``. The *prior-year* comparative comes from
the same filing (period end − 1 year ± 40 days), which keeps growth rates on
one consistent basis even when the company restates. Prior-year values that
the same filing reports are never used as the "current" value, so a
comparative repeated in a later 10-K cannot be mistaken for new information.

Market capitalisation (split-robust)
------------------------------------
Panel prices are split- *and* dividend-adjusted (``auto_adjust=True``), so
they cannot be multiplied by an as-reported share count. Instead::

    mcap_t = shares_f × S(shares_date) × close_f × (adj_close_t / adj_close_f)

* ``close_f`` is Yahoo's ``Close`` with ``auto_adjust=False`` on the
  reference date *f* (the first session the filing can be used). Yahoo's
  ``Close`` is split-adjusted to today but not dividend-adjusted.
* ``S(x)`` is the product of all split ratios with ex-date after *x*, so
  ``close_f × S(f)`` is the raw traded price at *f* and
  ``shares × S(shares_date) / S(f)`` restates the share count to *f*'s basis.
  Splits after *f* cancel out of the product, so the result does not depend
  on future data or on the day the prices were downloaded.
* ``adj_close_t / adj_close_f`` rolls the value forward with the panel's own
  total-return prices. Over the ≤18 months a filing is used this drifts up by
  the dividends paid (≈1–3%), a small and cross-sectionally similar bias,
  chosen because it keeps every day's value tied to the panel prices the
  backtest actually trades.

Layer rule: ``data/`` imports nothing from the rest of the project.
"""
from __future__ import annotations

import gzip
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ._http import USER_AGENT

logger = logging.getLogger(__name__)

SEC_CACHE = Path(__file__).parent / "cache" / "sec"
FACTS_DIR = SEC_CACHE / "companyfacts"
COMPACT_PATH = SEC_CACHE / "fundamentals_annual.parquet"
ACCOUNTING_PATH = SEC_CACHE / "accounting_annual.parquet"
TICKER_MAP_PATH = SEC_CACHE / "company_tickers.json"
ACTIONS_CLOSE_PATH = SEC_CACHE / "yf_close_unadjusted.parquet"
ACTIONS_SPLITS_PATH = SEC_CACHE / "yf_splits.parquet"

MIN_INTERVAL = 0.15          # seconds between requests (< 8 requests / second)
ANNUAL_FORMS = ("10-K", "10-K/A")
# Data-quality floor: share counts under one million are tagging errors in this
# universe (placeholder values such as 12345, subsidiary or single-class
# counts); they are treated as missing.
MIN_SHARES = 1e6

REVENUE_TAGS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet")
COST_TAGS = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
NET_INCOME_TAGS = ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic")
CFO_TAGS = ("NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")
EQUITY_TAGS = ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")

RECORD_COLUMNS = ["accn", "form", "filed", "period_end", "revenue", "revenue_prior", "cost_of_revenue",
                  "gross_profit", "net_income", "cfo", "assets", "assets_prior", "equity",
                  "shares", "shares_date"]

# Holding-company reorganisations / re-domiciles: the traded line is continuous
# but SEC's ticker map points at the new registrant, whose XBRL history starts
# at the reorganisation. Each predecessor CIK (verified by entity name) is used
# only for filings made before the current registrant's first annual report,
# so a predecessor that keeps filing as a subsidiary never mixes in.
PREDECESSOR_CIKS: dict[str, tuple[int, ...]] = {
    "XOM": (34088,),            # Exxon Mobil Corporation
    "GOOGL": (1288776,),        # Google Inc. (Alphabet from 2015)
    "GOOG": (1288776,),
    "DIS": (1001039,),          # Walt Disney Co (TWDC Enterprises 18)
    "CI": (701221,),            # Cigna Corp (pre-2018 Express Scripts deal)
    "BLK": (1364742,),          # BlackRock (now BlackRock Finance, Inc.)
    "APA": (6769,),             # Apache Corp
    "MDT": (64670,),            # Medtronic Inc (pre-2015 inversion)
    "ETN": (31277,),            # Eaton Corp (pre-2012 re-domicile)
    "ICE": (1174746,),          # IntercontinentalExchange Inc
    "AVGO": (1441634,),         # Avago Technologies
    "VTRS": (69499, 1623613),   # Mylan Inc, Mylan N.V.
    "STE": (815065, 1624899),   # STERIS
}

# Pre-registration v9 section C: field -> (XBRL tags, is an annual flow). With
# several tags the largest current-period value wins.
ACCOUNTING_TAGS: dict[str, tuple[tuple[str, ...], bool]] = {
    "operating_income": (("OperatingIncomeLoss",), True),
    "rd": (("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
           True),
    "receivables": (("AccountsReceivableNetCurrent",), False),
    "inventory": (("InventoryNet",), False),
    "payables": (("AccountsPayableCurrent",), False),
    "assets_current": (("AssetsCurrent",), False),
    "liabilities_current": (("LiabilitiesCurrent",), False),
    "lt_debt": (("LongTermDebtNoncurrent",), False),
}
ACCOUNTING_COLUMNS = [*RECORD_COLUMNS, *ACCOUNTING_TAGS]

_last_request = 0.0


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _get(url: str, retries: int = 4) -> bytes:
    global _last_request
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            logger.warning("SEC %s -> HTTP %s (attempt %d)", url, exc.code, attempt + 1)
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.warning("SEC %s -> %s (attempt %d)", url, exc, attempt + 1)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"SEC request failed: {url}")


def ticker_to_cik(refresh: bool = False) -> dict[str, int]:
    """SEC ticker -> CIK map (tickers upper-case, class separator '-')."""
    if refresh or not TICKER_MAP_PATH.exists():
        SEC_CACHE.mkdir(parents=True, exist_ok=True)
        TICKER_MAP_PATH.write_bytes(_get("https://www.sec.gov/files/company_tickers.json"))
    data = json.loads(TICKER_MAP_PATH.read_text())
    out: dict[str, int] = {}
    for row in data.values():
        out.setdefault(str(row["ticker"]).upper().replace(".", "-"), int(row["cik_str"]))
    return out


def _lookup_cik(ticker: str, cmap: dict[str, int]) -> int | None:
    t = ticker.upper().replace(".", "-")
    for cand in (t, t.replace("-", ""), t.split("-")[0] + "-A" if "-" in t else t):
        if cand in cmap:
            return cmap[cand]
    return None


def fetch_companyfacts(cik: int, refresh: bool = False) -> dict | None:
    """Company facts JSON for one CIK (gzip-cached on disk). None if SEC has none."""
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = FACTS_DIR / f"CIK{cik:010d}.json.gz"
    if path.exists() and not refresh:
        return json.loads(gzip.decompress(path.read_bytes()))
    try:
        raw = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    except urllib.error.HTTPError:
        return None
    path.write_bytes(gzip.compress(raw))
    return json.loads(raw)


# ── Fact selection (pure; unit tested) ───────────────────────────────────────

def _facts(cf: dict, taxonomy: str, tag: str, unit: str) -> pd.DataFrame:
    rows = cf.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("start", "fp", "frame"):
        if col not in df:
            df[col] = None
    df = df[df["form"].isin(ANNUAL_FORMS) & (df["fp"] == "FY")].copy()
    if df.empty:
        return df
    df["end"] = pd.to_datetime(df["end"])
    df["start"] = pd.to_datetime(df["start"])
    df["filed"] = pd.to_datetime(df["filed"])
    df["val"] = df["val"].astype(float)
    return df


def _pick(df: pd.DataFrame, target: pd.Timestamp, flow: bool, tol_days: int) -> float:
    """The value in one filing's facts ending near ``target`` (annual if flow)."""
    if df.empty:
        return np.nan
    d = df[(df["end"] - target).abs() <= pd.Timedelta(days=tol_days)]
    if flow:
        dur = (d["end"] - d["start"]).dt.days
        d = d.assign(_dur=dur)[(dur >= 300) & (dur <= 400)]
        if d.empty:
            return np.nan
        d = d.assign(_k=(d["_dur"] - 365).abs()).sort_values(["_k"], kind="stable")
    else:
        d = d.assign(_k=(d["end"] - target).abs()).sort_values(["_k"], kind="stable")
    return float(d["val"].iloc[0]) if len(d) else np.nan


def _by_filing(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {a: g for a, g in df.groupby("accn")} if not df.empty else {}


def extract_annual_records(cf: dict) -> pd.DataFrame:
    """One row per annual filing (10-K / 10-K/A) with as-reported values.

    Amendments are kept as their own rows (with their own ``filed`` date);
    ``point_in_time_records`` decides which row is current on each date.
    """
    usd = lambda tag: _facts(cf, "us-gaap", tag, "USD")  # noqa: E731
    assets = _by_filing(usd("Assets"))
    groups = {
        "revenue": [(t, _by_filing(usd(t))) for t in REVENUE_TAGS],
        "cost": [(t, _by_filing(usd(t))) for t in COST_TAGS],
        "gp": [("GrossProfit", _by_filing(usd("GrossProfit")))],
        "ni": [(t, _by_filing(usd(t))) for t in NET_INCOME_TAGS],
        "cfo": [(t, _by_filing(usd(t))) for t in CFO_TAGS],
        "equity": [(t, _by_filing(usd(t))) for t in EQUITY_TAGS],
    }
    dei_sh = _by_filing(_facts(cf, "dei", "EntityCommonStockSharesOutstanding", "shares"))
    gaap_sh = _by_filing(_facts(cf, "us-gaap", "CommonStockSharesOutstanding", "shares"))

    accns: dict[str, tuple] = {}
    for src in [assets, *[m for grp in groups.values() for _, m in grp]]:
        for a, g in src.items():
            if a not in accns:
                accns[a] = (g["form"].iloc[0], g["filed"].min())

    recs = []
    for a, (form, filed) in accns.items():
        # Fiscal period end: latest balance-sheet date, else latest annual flow end.
        if a in assets:
            period_end = assets[a]["end"].max()
        else:
            ends = []
            for grp in groups.values():
                for _, m in grp:
                    if a in m:
                        g = m[a]
                        dur = (g["end"] - g["start"]).dt.days
                        ends.extend(g.loc[(dur >= 300) & (dur <= 400), "end"].tolist())
            if not ends:
                continue
            period_end = max(ends)
        prior_end = period_end - pd.DateOffset(years=1)

        def first(grp, flow, target=period_end, tol=10):
            for _, m in grp:
                if a in m:
                    v = _pick(m[a], target, flow, tol)
                    if np.isfinite(v):
                        return v
            return np.nan

        # Revenue: the largest current-year value across tags, prior from the same tag.
        rev, rev_prior, best = np.nan, np.nan, -np.inf
        for _, m in groups["revenue"]:
            if a in m:
                v = _pick(m[a], period_end, True, 10)
                if np.isfinite(v) and v > best:
                    best, rev = v, v
                    rev_prior = _pick(m[a], prior_end, True, 40)
        cost = first(groups["cost"], True)
        gp = first(groups["gp"], True)
        if not np.isfinite(gp) and np.isfinite(rev) and np.isfinite(cost):
            gp = rev - cost
        a_cur = _pick(assets[a], period_end, False, 10) if a in assets else np.nan
        a_pri = _pick(assets[a], prior_end, False, 40) if a in assets else np.nan

        shares, sdate = np.nan, pd.NaT
        if a in dei_sh:
            g = dei_sh[a]
            last = g["end"].max()
            # One fact per share class on the cover date: sum the classes.
            shares, sdate = float(g.loc[g["end"] == last, "val"].drop_duplicates().sum()), last
        if not (np.isfinite(shares) and shares >= MIN_SHARES) and a in gaap_sh:
            v = _pick(gaap_sh[a], period_end, False, 10)
            if np.isfinite(v) and v >= MIN_SHARES:
                shares, sdate = v, period_end
        if not (np.isfinite(shares) and shares >= MIN_SHARES):
            shares, sdate = np.nan, pd.NaT

        recs.append({"accn": a, "form": form, "filed": filed, "period_end": period_end,
                     "revenue": rev, "revenue_prior": rev_prior, "cost_of_revenue": cost,
                     "gross_profit": gp, "net_income": first(groups["ni"], True),
                     "cfo": first(groups["cfo"], True), "assets": a_cur, "assets_prior": a_pri,
                     "equity": first(groups["equity"], False), "shares": shares, "shares_date": sdate})
    out = pd.DataFrame(recs, columns=RECORD_COLUMNS)
    for col in ("filed", "period_end", "shares_date"):
        out[col] = pd.to_datetime(out[col])
    for col in RECORD_COLUMNS:
        if col not in ("accn", "form", "filed", "period_end", "shares_date"):
            out[col] = out[col].astype(float)
    return out.sort_values(["filed", "accn"]).reset_index(drop=True)


def extract_accounting_records(cf: dict) -> pd.DataFrame:
    """``extract_annual_records`` plus the ``ACCOUNTING_TAGS`` columns.

    Each extra value is the one the same filing reports for its own fiscal
    period end (annual duration for flows), never a prior-year comparative.
    """
    base = extract_annual_records(cf)
    for field, (tags, flow) in ACCOUNTING_TAGS.items():
        per_tag = [_by_filing(_facts(cf, "us-gaap", tag, "USD")) for tag in tags]
        vals = []
        for a, pe in zip(base["accn"], base["period_end"]):
            found = [v for m in per_tag if a in m for v in [_pick(m[a], pe, flow, 10)] if np.isfinite(v)]
            vals.append(max(found) if found else np.nan)
        base[field] = np.asarray(vals, dtype=float)
    return base[ACCOUNTING_COLUMNS]


VALUE_FIELDS = ["revenue", "revenue_prior", "cost_of_revenue", "gross_profit", "net_income", "cfo",
                "assets", "assets_prior", "equity", "shares", "shares_date"]
PREV_FIELDS = ("assets", "revenue", "shares", "shares_date")
ACCOUNTING_VALUE_FIELDS = [*VALUE_FIELDS, *ACCOUNTING_TAGS]


def point_in_time_records(records: pd.DataFrame, fields=VALUE_FIELDS,
                          prev_fields=PREV_FIELDS) -> pd.DataFrame:
    """Collapse filings into the sequence of 'current annual report' states.

    Walking filings in ``filed`` order, the current state is the record with
    the latest fiscal ``period_end``; an amendment (10-K/A) for that same
    period overrides the fields it reports and inherits the rest; a filing
    for an *older* period (e.g. a late amendment) never replaces a newer one.
    Each output row is the state that became public on ``filed``; it also
    carries the previous fiscal year's state of ``prev_fields`` as ``prev_*``
    columns (for growth fallbacks, share issuance and year-over-year changes).
    """
    if records.empty:
        return pd.DataFrame(columns=["filed", "period_end", *fields])
    records = records.sort_values(["filed", "accn"])
    by_period: dict[pd.Timestamp, dict] = {}
    current: pd.Timestamp | None = None
    rows = []
    for _, r in records.iterrows():
        pe = r["period_end"]
        if current is not None and pe < current - pd.Timedelta(days=10):
            # Late filing about an older year: update history, do not emit.
            base = by_period.get(pe, {})
            by_period[pe] = {**base, **{k: r[k] for k in fields if pd.notna(r[k])}}
            continue
        key = current if (current is not None and abs((pe - current).days) <= 10) else pe
        base = by_period.get(key, {}) if key == current else {}
        state = {**base, **{k: r[k] for k in fields if pd.notna(r[k])}}
        by_period[key] = state
        current = key
        prev = None
        for p, st in by_period.items():
            if abs((p - (key - pd.DateOffset(years=1))).days) <= 40:
                prev = st
        row = {"filed": r["filed"], "period_end": key, **{k: state.get(k, np.nan) for k in fields}}
        for k in prev_fields:
            row[f"prev_{k}"] = prev.get(k, np.nan) if prev else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    # Several filings on one day: the last one wins.
    return out.groupby("filed", as_index=False).last().sort_values("filed").reset_index(drop=True)


# ── Bulk loading ─────────────────────────────────────────────────────────────

def _load_records(tickers: list[str], path: Path, marker_name: str, extract,
                  refresh: bool, refetch: bool | None = None) -> pd.DataFrame:
    """Per-filing records from ``extract(companyfacts)`` for ``tickers``.

    Cached as one compact parquet at ``path``; company facts JSONs are cached
    per CIK. Tickers missing from the compact cache are fetched; ``refresh``
    refetches all. Predecessor CIKs fill the years before the registrant's own
    first annual report. ``refetch=False`` rebuilds the records from the cached
    company facts without downloading them again (default: same as ``refresh``).
    """
    refetch = refresh if refetch is None else refetch
    cached = pd.DataFrame()
    if path.exists() and not refresh:
        cached = pd.read_parquet(path)
    done = set(cached["ticker"].unique()) if not cached.empty else set()
    done_marker = SEC_CACHE / marker_name
    if done_marker.exists() and not refresh:
        done |= set(json.loads(done_marker.read_text()))
    todo = [t for t in tickers if t not in done]
    if todo:
        cmap = ticker_to_cik()
        frames = [cached] if not cached.empty else []
        for i, t in enumerate(todo):
            cik = _lookup_cik(t, cmap)
            if cik is None:
                logger.warning("No SEC CIK for %s", t)
                continue
            try:
                cf = fetch_companyfacts(cik, refresh=refetch)
            except Exception as exc:  # keep going; report at the end
                logger.warning("companyfacts %s (CIK %s) failed: %s", t, cik, exc)
                continue
            if cf is None:
                continue
            rec = extract(cf).assign(cik=cik)
            first_own = rec["filed"].min() if not rec.empty else pd.Timestamp.max
            for pcik in PREDECESSOR_CIKS.get(t, ()):
                pcf = fetch_companyfacts(pcik, refresh=refetch)
                if pcf is None:
                    continue
                prec = extract(pcf)
                prec = prec[prec["filed"] < first_own]
                if not prec.empty:
                    rec = pd.concat([prec.assign(cik=pcik), rec], ignore_index=True)
            if not rec.empty:
                frames.append(rec.sort_values(["filed", "accn"]).assign(ticker=t))
            if (i + 1) % 50 == 0:
                logger.info("SEC %s: %d / %d", marker_name, i + 1, len(todo))
        cached = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        SEC_CACHE.mkdir(parents=True, exist_ok=True)
        if not cached.empty:
            cached.to_parquet(path)
        done_marker.write_text(json.dumps(sorted(done | set(todo))))
    if cached.empty:
        return cached
    return cached[cached["ticker"].isin(tickers)].reset_index(drop=True)


def load_fundamentals(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Annual filing records for ``tickers`` (long format, column ``ticker``)."""
    return _load_records(tickers, COMPACT_PATH, "fundamentals_tickers.json", extract_annual_records, refresh)


def load_accounting(tickers: list[str], refresh: bool = False, refetch: bool | None = None) -> pd.DataFrame:
    """Annual filing records with the v9 accounting columns (own cache file).
    ``refetch=False`` rebuilds them from the company facts already cached."""
    return _load_records(tickers, ACCOUNTING_PATH, "accounting_tickers.json", extract_accounting_records,
                         refresh, refetch)


def load_price_actions(tickers: list[str], start: str = "2007-01-01", end: str | None = None,
                       refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, splits): Yahoo ``Close`` with ``auto_adjust=False`` (split- but
    not dividend-adjusted) and split ratios (date x ticker, 0/NaN = none)."""
    if ACTIONS_CLOSE_PATH.exists() and ACTIONS_SPLITS_PATH.exists() and not refresh:
        close = pd.read_parquet(ACTIONS_CLOSE_PATH)
        splits = pd.read_parquet(ACTIONS_SPLITS_PATH)
        missing = [t for t in tickers if t not in close.columns or close[t].notna().sum() == 0]
        # Drop failed (all-NaN) columns so a retry can fill them.
        close = close.drop(columns=[t for t in missing if t in close.columns])
        splits = splits.drop(columns=[t for t in missing if t in splits.columns])
    else:
        close, splits, missing = pd.DataFrame(), pd.DataFrame(), list(tickers)
    if missing:
        import yfinance as yf
        cs, ss = [], []
        for i in range(0, len(missing), 100):
            chunk = missing[i:i + 100]
            raw = yf.download(chunk, start=start, end=end, auto_adjust=False, actions=True,
                              progress=False, group_by="column", threads=True)
            if raw.empty:
                continue
            for name, acc in (("Close", cs), ("Stock Splits", ss)):
                sub = raw[name] if name in raw.columns.get_level_values(0) else pd.DataFrame(index=raw.index)
                if isinstance(sub, pd.Series):
                    sub = sub.to_frame(chunk[0])
                acc.append(sub)
        if cs:
            new_c = pd.concat(cs, axis=1)
            new_s = pd.concat(ss, axis=1).reindex(columns=new_c.columns)
            for df in (new_c, new_s):
                df.index = pd.DatetimeIndex(df.index).tz_localize(None)
            close = new_c if close.empty else close.join(new_c, how="outer")
            splits = new_s if splits.empty else splits.join(new_s, how="outer")
            SEC_CACHE.mkdir(parents=True, exist_ok=True)
            close.sort_index().to_parquet(ACTIONS_CLOSE_PATH)
            splits.sort_index().to_parquet(ACTIONS_SPLITS_PATH)
    cols = [t for t in tickers if t in close.columns]
    return close[cols].sort_index(), splits.reindex(columns=cols).sort_index()


def split_factor_after(splits: pd.Series, dates) -> pd.Series:
    """S(x): product of split ratios with ex-date strictly after each date in ``dates``."""
    s = splits.dropna()
    s = s[s > 0]
    dates = pd.DatetimeIndex(dates)
    if s.empty:
        return pd.Series(1.0, index=dates)
    s = s.sort_index()
    log_after = np.log(s.to_numpy())[::-1].cumsum()[::-1]  # sum over splits at index >= i
    pos = np.searchsorted(s.index.values, dates.values, side="right")  # first split strictly after
    vals = np.where(pos < len(s), np.exp(np.append(log_after, 0.0)[pos]), 1.0)
    return pd.Series(vals, index=dates)
