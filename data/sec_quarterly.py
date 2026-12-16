"""Point-in-time quarterly EPS and annual net-payout items from SEC XBRL
company facts (pre-registration v6, rows 3 ``sue_drift`` and 4 ``payout_yield``).

Uses the same cached company-facts JSONs as ``data/sec_fundamentals.py``
(``data/cache/sec/companyfacts/``), fetched with the same generic User-Agent.

Quarterly EPS (``extract_quarterly_eps``)
-----------------------------------------
* Tag: ``EarningsPerShareDiluted``; for a fiscal period with no diluted value,
  ``EarningsPerShareBasic``.
* Forms 10-Q / 10-K (and their amendments). Three-month facts are those with
  a duration of 80–100 days; fiscal years are 350–380 days.
* **As first reported:** each fiscal period's value is the one in the
  *earliest* filing that reports it, usable from that filing's date. Later
  restatements and comparatives repeated in later filings are ignored, so no
  value is ever used before it was public.
* **Fiscal Q4:** when no three-month fact for the last quarter of a fiscal
  year has been filed, Q4 = FY − Q1 − Q2 − Q3 of that fiscal year (the three
  quarters ending inside it), usable from the latest of the four filing dates.
  If a direct three-month value is filed earlier than (or on the same day as)
  the derivation becomes possible, the direct value wins.
* **Splits:** a value first reported in a filing filed on date ``f`` is on the
  share basis of ``f``. ``eps_split_adjusted`` divides it by ``S(f)`` (product
  of split ratios after ``f``), putting every quarter on one basis. SUE is a
  ratio of EPS differences, so the common factor of future splits cancels and
  nothing depends on data after the decision date.

Net payout (``extract_annual_payout``)
--------------------------------------
Per 10-K / 10-K/A filing, the current fiscal-year values of dividends
(``PaymentsOfDividends``, else ``PaymentsOfDividendsCommonStock``),
repurchases (``PaymentsForRepurchaseOfCommonStock``) and issuance proceeds
(``ProceedsFromIssuanceOfCommonStock``). ``point_in_time_payout`` applies the
annual pipeline's amendment rules, then net payout = dividends + repurchases −
issuance, where a missing item counts as 0 only if at least one of the three
is reported for that fiscal year (otherwise NaN).

Layer rule: ``data/`` imports nothing from the rest of the project except
``data`` itself.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from data.sec_fundamentals import (PREDECESSOR_CIKS, SEC_CACHE, _by_filing, _facts, _lookup_cik,
                                   _pick, fetch_companyfacts, split_factor_after, ticker_to_cik)

logger = logging.getLogger(__name__)

EPS_PATH = SEC_CACHE / "eps_quarterly.parquet"
PAYOUT_PATH = SEC_CACHE / "payout_annual.parquet"
EPS_TAGS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")
EPS_FORMS = ("10-Q", "10-Q/A", "10-K", "10-K/A")
QUARTER_DAYS = (80, 100)
YEAR_DAYS = (350, 380)
DIVIDEND_TAGS = ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock")
REPURCHASE_TAGS = ("PaymentsForRepurchaseOfCommonStock",)
ISSUANCE_TAGS = ("ProceedsFromIssuanceOfCommonStock",)

EPS_COLUMNS = ["period_start", "period_end", "eps", "filed", "derived", "tag"]
PAYOUT_COLUMNS = ["accn", "form", "filed", "period_end", "dividends", "repurchases", "issuance"]


# ── Quarterly EPS (pure; unit tested) ────────────────────────────────────────

def _eps_facts(cf: dict, tag: str) -> pd.DataFrame:
    rows = cf.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD/shares", [])
    df = pd.DataFrame(rows)
    if df.empty or "start" not in df:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "dur"])
    df = df[df["form"].isin(EPS_FORMS)].copy()
    if df.empty:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "dur"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df["val"] = df["val"].astype(float)
    df["dur"] = (df["end"] - df["start"]).dt.days
    return df[np.isfinite(df["val"])][["start", "end", "val", "filed", "dur"]]


def _first_reported(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (start, end): the value from the earliest filing."""
    if df.empty:
        return df
    return (df.sort_values(["filed"], kind="stable")
              .groupby(["start", "end"], as_index=False).first())


def _same_period(a: pd.Timestamp, b: pd.Timestamp, tol: int = 10) -> bool:
    return abs((a - b).days) <= tol


def extract_quarterly_eps(cf: dict) -> pd.DataFrame:
    """Quarterly EPS events, as first reported, with Q4 derived when needed.

    Columns: period_start, period_end, eps, filed (date usable from the
    first session after), derived (bool), tag. One row per fiscal quarter.
    """
    per_tag = {t: _eps_facts(cf, t) for t in EPS_TAGS}
    quarters, years = [], []
    for tag in EPS_TAGS:
        df = per_tag[tag]
        q = _first_reported(df[(df["dur"] >= QUARTER_DAYS[0]) & (df["dur"] <= QUARTER_DAYS[1])])
        y = _first_reported(df[(df["dur"] >= YEAR_DAYS[0]) & (df["dur"] <= YEAR_DAYS[1])])
        quarters.append(q.assign(tag=tag))
        years.append(y.assign(tag=tag))
    # Diluted first; a period missing a diluted value falls back to basic.
    q = _merge_fallback(quarters)
    y = _merge_fallback(years)

    events = [{"period_start": r.start, "period_end": r.end, "eps": r.val, "filed": r.filed,
               "derived": False, "tag": r.tag} for r in q.itertuples()]
    for r in y.itertuples():
        inside = q[(q["start"] >= r.start - pd.Timedelta(days=10))
                   & (q["end"] <= r.end - pd.Timedelta(days=60))]
        inside = inside.sort_values("end").drop_duplicates("end", keep="first")
        if len(inside) != 3:
            continue
        q4_start = inside["end"].max() + pd.Timedelta(days=1)
        filed = max(r.filed, inside["filed"].max())
        val = r.val - inside["val"].sum()
        direct = [e for e in events if not e["derived"] and _same_period(e["period_end"], r.end)]
        if direct and min(e["filed"] for e in direct) <= filed:
            continue  # a three-month Q4 value was public first
        events = [e for e in events if not _same_period(e["period_end"], r.end)]
        events.append({"period_start": q4_start, "period_end": r.end, "eps": val, "filed": filed,
                       "derived": True, "tag": r.tag})
    out = pd.DataFrame(events, columns=EPS_COLUMNS)
    if out.empty:
        return out
    # Overlapping three-month periods with the same end (rare tagging noise): earliest filed.
    out = out.sort_values(["period_end", "filed"], kind="stable").drop_duplicates("period_end")
    out["derived"] = out["derived"].astype(bool)
    return out.sort_values("period_end").reset_index(drop=True)


def _merge_fallback(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Union of per-tag frames; a period already covered by an earlier tag is skipped."""
    out = frames[0]
    for f in frames[1:]:
        if f.empty:
            continue
        if out.empty:
            out = f
            continue
        have = out["end"].to_numpy()
        keep = [not (np.abs((have - e) / np.timedelta64(1, "D")) <= 10).any() for e in f["end"].to_numpy()]
        out = pd.concat([out, f[keep]], ignore_index=True)
    return out.reset_index(drop=True) if not out.empty else out


def eps_split_adjusted(events: pd.DataFrame, splits: pd.Series | None) -> pd.DataFrame:
    """EPS on one share basis: value / S(filed)."""
    if events.empty:
        return events.assign(eps_adj=pd.Series(dtype=float))
    sp = splits if splits is not None else pd.Series(dtype=float)
    s = split_factor_after(sp, events["filed"]).to_numpy()
    return events.assign(eps_adj=events["eps"].to_numpy(dtype=float) / s)


# ── Annual payout items (pure; unit tested) ──────────────────────────────────

def extract_annual_payout(cf: dict) -> pd.DataFrame:
    """One row per 10-K / 10-K/A with the current-year payout items (NaN if not reported)."""
    usd = lambda tag: _by_filing(_facts(cf, "us-gaap", tag, "USD"))  # noqa: E731
    groups = {"dividends": [usd(t) for t in DIVIDEND_TAGS],
              "repurchases": [usd(t) for t in REPURCHASE_TAGS],
              "issuance": [usd(t) for t in ISSUANCE_TAGS]}
    assets = usd("Assets")
    accns: dict[str, tuple] = {}
    for grp in groups.values():
        for m in grp:
            for a, g in m.items():
                if a not in accns:
                    accns[a] = (g["form"].iloc[0], g["filed"].min())
    recs = []
    for a, (form, filed) in accns.items():
        if a in assets:
            period_end = assets[a]["end"].max()
        else:
            ends = []
            for grp in groups.values():
                for m in grp:
                    if a in m:
                        g = m[a]
                        dur = (g["end"] - g["start"]).dt.days
                        ends.extend(g.loc[(dur >= 300) & (dur <= 400), "end"].tolist())
            if not ends:
                continue
            period_end = max(ends)
        row = {"accn": a, "form": form, "filed": filed, "period_end": period_end}
        for field, grp in groups.items():
            v = np.nan
            for m in grp:
                if a in m:
                    v = _pick(m[a], period_end, True, 10)
                    if np.isfinite(v):
                        break
            row[field] = v
        recs.append(row)
    out = pd.DataFrame(recs, columns=PAYOUT_COLUMNS)
    for col in ("filed", "period_end"):
        out[col] = pd.to_datetime(out[col])
    for col in ("dividends", "repurchases", "issuance"):
        out[col] = out[col].astype(float)
    return out.sort_values(["filed", "accn"]).reset_index(drop=True)


def point_in_time_payout(records: pd.DataFrame) -> pd.DataFrame:
    """Sequence of 'current 10-K' payout states, with ``net_payout``.

    Same rules as ``point_in_time_records``: an amendment for the current
    fiscal year overrides the items it reports; a late filing about an older
    year never replaces a newer one; several filings on one day -> last wins.
    """
    cols = ["filed", "period_end", "dividends", "repurchases", "issuance", "net_payout"]
    if records.empty:
        return pd.DataFrame(columns=cols)
    fields = ("dividends", "repurchases", "issuance")
    state: dict = {}
    current = None
    rows = []
    for _, r in records.sort_values(["filed", "accn"]).iterrows():
        pe = r["period_end"]
        if current is not None and pe < current - pd.Timedelta(days=10):
            continue
        same = current is not None and abs((pe - current).days) <= 10
        base = state if same else {}
        state = {**base, **{k: r[k] for k in fields if pd.notna(r[k])}}
        current = current if same else pe
        vals = [state.get(k, np.nan) for k in fields]
        if all(pd.isna(v) for v in vals):
            net = np.nan
        else:
            d, b, i = (0.0 if pd.isna(v) else float(v) for v in vals)
            net = d + b - i
        rows.append({"filed": r["filed"], "period_end": current, "dividends": vals[0],
                     "repurchases": vals[1], "issuance": vals[2], "net_payout": net})
    out = pd.DataFrame(rows, columns=cols)
    return out.groupby("filed", as_index=False).last().sort_values("filed").reset_index(drop=True)


# ── Bulk loading ─────────────────────────────────────────────────────────────

def _load(tickers: list[str], path, marker_name: str, extract, refresh: bool) -> pd.DataFrame:
    cached = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame()
    marker = SEC_CACHE / marker_name
    done = set(json.loads(marker.read_text())) if marker.exists() and not refresh else set()
    todo = [t for t in tickers if t not in done]
    if todo:
        cmap = ticker_to_cik()
        frames = [cached] if not cached.empty else []
        for i, t in enumerate(todo):
            cik = _lookup_cik(t, cmap)
            if cik is None:
                continue
            try:
                cf = fetch_companyfacts(cik, refresh=refresh)
            except Exception as exc:  # keep going
                logger.warning("companyfacts %s (CIK %s) failed: %s", t, cik, exc)
                continue
            if cf is None:
                continue
            rec = extract(cf).assign(cik=cik)
            first_own = rec["filed"].min() if not rec.empty else pd.Timestamp.max
            for pcik in PREDECESSOR_CIKS.get(t, ()):
                pcf = fetch_companyfacts(pcik, refresh=refresh)
                if pcf is None:
                    continue
                prec = extract(pcf)
                prec = prec[prec["filed"] < first_own]
                if not prec.empty:
                    rec = pd.concat([prec.assign(cik=pcik), rec], ignore_index=True)
            if not rec.empty:
                frames.append(rec.assign(ticker=t))
            if (i + 1) % 100 == 0:
                logger.info("SEC %s: %d / %d", marker_name, i + 1, len(todo))
        cached = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        SEC_CACHE.mkdir(parents=True, exist_ok=True)
        if not cached.empty:
            cached.to_parquet(path)
        marker.write_text(json.dumps(sorted(done | set(todo))))
    if cached.empty:
        return cached
    return cached[cached["ticker"].isin(tickers)].reset_index(drop=True)


def _combine_predecessor_eps(rec: pd.DataFrame) -> pd.DataFrame:
    """One row per fiscal quarter across registrant and predecessor: earliest filed wins."""
    rec = rec.sort_values(["period_end", "filed"], kind="stable")
    keep, ends = [], []
    for r in rec.itertuples():
        if any(abs((r.period_end - e).days) <= 10 for e in ends):
            continue
        keep.append(r.Index)
        ends.append(r.period_end)
    return rec.loc[keep].reset_index(drop=True)


def load_quarterly_eps(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Quarterly EPS events for ``tickers`` (long format, columns + ``ticker``, ``cik``)."""
    out = _load(tickers, EPS_PATH, "eps_quarterly_tickers.json", extract_quarterly_eps, refresh)
    if out.empty:
        return out
    parts = [_combine_predecessor_eps(g) if g["cik"].nunique() > 1 else g
             for _, g in out.groupby("ticker", sort=False)]
    return pd.concat(parts, ignore_index=True)


def load_annual_payout(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """10-K payout records for ``tickers`` (long format, columns + ``ticker``, ``cik``)."""
    return _load(tickers, PAYOUT_PATH, "payout_annual_tickers.json", extract_annual_payout, refresh)
