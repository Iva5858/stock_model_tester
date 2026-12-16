"""Point-in-time fundamental signals from SEC 10-K filings (2009+).

Two signal providers (pre-registered as rows 3a / 3b of
``docs/research/PREREGISTRATION_v4.md``):

* ``fundamentals`` -> dict of eight date x ticker frames:
  ``gross_profitability`` (gross profit / assets, Novy-Marx 2013), ``roa``
  (net income / assets), ``accruals`` ((net income − operating cash flow) /
  assets, Sloan 1996), ``asset_growth`` (yoy, Cooper, Gulen & Schill 2008),
  ``share_issuance`` (yoy change in split-adjusted shares outstanding,
  Pontiff & Woodgate 2008), ``book_to_market`` (equity / market cap),
  ``earnings_yield`` (net income / market cap) and ``sales_growth`` (yoy).
* ``ml_scores_fund`` -> the unchanged walk-forward ``ml_scores`` model with
  those eight frames added as extra features (Gu, Kelly & Xiu 2020).

A third provider, ``accounting`` (pre-registration v9, section C, trials
197–199), builds ``cbop`` (cash-based operating profitability, Ball et al.
2016), ``fscore`` (Piotroski 2000 F-score), ``rd_to_mcap`` (R&D / market
cap, Chan, Lakonishok & Sougiannis 2001) and passes ``book_to_market``
through. It reads its own cache (``load_accounting``), so the frames above
are untouched. Pre-registration v10, section B (trials 211–213), adds
``gp_to_assets`` (Novy-Marx 2013), ``asset_growth`` (vs the previous fiscal
year's 10-K, Cooper, Gulen & Schill 2008) and ``accruals`` (Sloan 1996) to
the same provider, under the same no-carry-over rule.

Point-in-time rule: a filing's values are usable from the first trading
session strictly *after* its EDGAR ``filed`` date, forward-filled until the
next annual report, and dropped once they are more than 18 months old.
Market-cap ratios move daily with price (see ``data/sec_fundamentals.py``
for the split-robust market-cap construction).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from data.sec_fundamentals import (ACCOUNTING_VALUE_FIELDS, PREV_FIELDS, load_accounting, load_fundamentals,
                                   load_price_actions, point_in_time_records, split_factor_after)
from experiments.cross_sectional import eligible_universe, ml_scores
from experiments.providers import register_signal_provider

logger = logging.getLogger(__name__)

FEATURES = ("gross_profitability", "roa", "accruals", "asset_growth", "share_issuance",
            "book_to_market", "earnings_yield", "sales_growth")
MAX_STALE_MONTHS = 18
# Data-quality bounds on the market cap at the reference date; outside them the
# share count is a tagging error (e.g. one share class only) and the two
# market-cap ratios are left missing. Not tuned on returns.
MIN_MCAP, MAX_MCAP = 1e8, 1e13


def _ratio(num, den, positive_den: bool = True):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den) & ((den > 0) if positive_den else (den != 0))
    return np.where(ok, num / np.where(ok, den, 1.0), np.nan)


def _growth(cur, prior):
    return _ratio(cur, prior) - 1.0


def filing_features(pit: pd.DataFrame, splits: pd.Series | None = None) -> pd.DataFrame:
    """Per-filing (non-price) features from ``point_in_time_records`` output.

    Share counts are put on a common split basis with ``split_factor_after``
    before the year-over-year change is taken.
    """
    if pit.empty:
        return pd.DataFrame(columns=["filed", *FEATURES])
    sp = splits if splits is not None else pd.Series(dtype=float)
    s_cur = split_factor_after(sp, pd.to_datetime(pit["shares_date"]).fillna(pd.Timestamp("1900-01-01")))
    s_prev = split_factor_after(sp, pd.to_datetime(pit["prev_shares_date"]).fillna(pd.Timestamp("1900-01-01")))
    assets_prior = pit["assets_prior"].where(pit["assets_prior"].notna(), pit["prev_assets"])
    rev_prior = pit["revenue_prior"].where(pit["revenue_prior"].notna(), pit["prev_revenue"])
    out = pd.DataFrame({
        "filed": pd.to_datetime(pit["filed"]).to_numpy(),
        "gross_profitability": _ratio(pit["gross_profit"], pit["assets"]),
        "roa": _ratio(pit["net_income"], pit["assets"]),
        "accruals": _ratio(pit["net_income"] - pit["cfo"], pit["assets"]),
        "asset_growth": _growth(pit["assets"], assets_prior),
        "share_issuance": _growth(pit["shares"].to_numpy() * s_cur.to_numpy(),
                                  pit["prev_shares"].to_numpy() * s_prev.to_numpy()),
        "sales_growth": _growth(pit["revenue"], rev_prior),
        # Raw inputs for the market-cap ratios (combined with prices later).
        "equity": pit["equity"].to_numpy(dtype=float),
        "net_income": pit["net_income"].to_numpy(dtype=float),
        "shares_now_basis": pit["shares"].to_numpy(dtype=float) * s_cur.to_numpy(),
    })
    return out


def _available_from(dates: pd.DatetimeIndex, filed: pd.Series) -> np.ndarray:
    """Row position of the first session strictly after each filed date."""
    return np.searchsorted(dates.values, pd.to_datetime(filed).values, side="right")


def _daily_state(dates: pd.DatetimeIndex, feats: pd.DataFrame, adj_close: pd.Series,
                 close_unadj: pd.Series | None, cols, max_stale_months: int,
                 carry_missing: bool = True) -> pd.DataFrame | None:
    """One ticker's per-filing ``cols`` as a daily point-in-time frame plus the
    split-robust market cap ``mcap``; None when no filing is usable in ``dates``.

    ``feats`` needs ``filed`` and ``shares_now_basis`` besides ``cols``.
    ``carry_missing`` (the v4 behaviour) lets a value a newer filing does not
    report carry over from an older one; with False every value comes from the
    latest filing only, so nothing outlives the 18-month limit of its own filing.
    """
    n = len(dates)
    if feats.empty:
        return None
    pos = _available_from(dates, feats["filed"])
    f = feats.assign(_pos=pos)
    f = f[f["_pos"] < n].groupby("_pos").last()  # same first session: latest filing wins
    if f.empty:
        return None
    idx = dates[f.index.to_numpy()]

    adj = adj_close.reindex(dates).ffill()
    unadj = close_unadj.reindex(dates).ffill() if close_unadj is not None else pd.Series(np.nan, index=dates)
    # mcap_t = shares (today's split basis) x Yahoo Close_f (today's split basis) x adj_t / adj_f
    k = f["shares_now_basis"].to_numpy() * unadj.iloc[f.index].to_numpy() / adj.iloc[f.index].to_numpy()
    mcap_ref = k * adj.iloc[f.index].to_numpy()
    k = np.where(np.isfinite(k) & (mcap_ref >= MIN_MCAP) & (mcap_ref <= MAX_MCAP), k, np.nan)

    ev = pd.DataFrame({c: f[c].to_numpy() for c in cols}, index=idx)
    ev["k"] = k
    ev["filed"] = pd.to_datetime(f["filed"]).to_numpy()
    if carry_missing:
        daily = ev.reindex(dates).ffill()
    else:
        last = np.searchsorted(idx.values, dates.values, side="right") - 1
        daily = ev.iloc[np.maximum(last, 0)].set_axis(dates)
        daily[last < 0] = np.nan
    fresh = dates.values <= (daily["filed"] + pd.DateOffset(months=max_stale_months)).values
    daily = daily.where(pd.Series(fresh, index=dates), axis=0)
    daily["mcap"] = daily["k"] * adj
    return daily


def daily_features(dates: pd.DatetimeIndex, feats: pd.DataFrame, adj_close: pd.Series,
                   close_unadj: pd.Series, max_stale_months: int = MAX_STALE_MONTHS) -> dict[str, pd.Series]:
    """Expand one ticker's per-filing features to a daily point-in-time series."""
    filing_cols = ("gross_profitability", "roa", "accruals", "asset_growth", "share_issuance", "sales_growth")
    daily = _daily_state(dates, feats, adj_close, close_unadj, (*filing_cols, "equity", "net_income"),
                         max_stale_months)
    if daily is None:
        return {f: pd.Series(np.nan, index=dates) for f in FEATURES}
    out = {c: daily[c] for c in filing_cols}
    out["book_to_market"] = pd.Series(_ratio(daily["equity"], daily["mcap"]), index=dates)
    out["earnings_yield"] = pd.Series(_ratio(daily["net_income"], daily["mcap"]), index=dates)
    return {name: out[name].astype(float) for name in FEATURES}


def build_fundamental_frames(dates: pd.DatetimeIndex, columns, records: pd.DataFrame,
                             adj_close: pd.DataFrame, close_unadj: pd.DataFrame,
                             splits: pd.DataFrame, max_stale_months: int = MAX_STALE_MONTHS,
                             ) -> dict[str, pd.DataFrame]:
    frames = {f: pd.DataFrame(np.nan, index=dates, columns=list(columns)) for f in FEATURES}
    if records.empty:
        return frames
    for t, rec in records.groupby("ticker"):
        if t not in frames["roa"].columns:
            continue
        sp = splits[t] if t in splits.columns else None
        pit = point_in_time_records(rec.drop(columns=[c for c in ("ticker", "cik") if c in rec]))
        feats = filing_features(pit, sp)
        cu = close_unadj[t] if t in close_unadj.columns else None
        daily = daily_features(dates, feats, adj_close[t], cu, max_stale_months)
        for name, s in daily.items():
            frames[name][t] = s.to_numpy()
    return frames


def _coverage(frames: dict[str, pd.DataFrame], valid: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    any_feat = sum(frames[f].notna().astype(int) for f in FEATURES) > 0
    by_year = (any_feat & valid).groupby(valid.index.year).sum().sum(axis=1) \
        / valid.groupby(valid.index.year).sum().sum(axis=1).replace(0, np.nan)
    since = valid.index >= "2010-06-01"
    miss = pd.Series({f: float(1 - (frames[f].notna() & valid)[since].to_numpy().sum()
                               / max(valid[since].to_numpy().sum(), 1)) for f in FEATURES})
    return by_year.rename("coverage"), miss.rename("missing_since_2010_06")


@register_signal_provider("fundamentals")
def fundamentals(panel, execution_lag: int = 1, refresh: bool = False,
                 **kw) -> tuple[dict[str, pd.DataFrame], dict]:
    """Eight point-in-time fundamental frames (date x ticker) for the panel."""
    c = panel.close
    tickers = [t for t in c.columns if t != "SPY"]
    records = load_fundamentals(tickers, refresh=refresh)
    close_unadj, splits = load_price_actions(tickers, refresh=refresh)
    frames = build_fundamental_frames(c.index, c.columns, records, c, close_unadj, splits)
    cov, miss = _coverage(frames, eligible_universe(panel))
    diag = {"coverage_by_year": cov, "missing_since_2010_06": miss,
            "tickers_with_filings": float(records["ticker"].nunique()) if not records.empty else 0.0}
    logger.info("fundamentals: %s tickers with filings", diag["tickers_with_filings"])
    return frames, diag


@register_signal_provider("ml_scores_fund")
def ml_scores_fund(panel, execution_lag: int = 1, refresh: bool = False,
                   **kw) -> tuple[pd.DataFrame, dict]:
    """The v3 ``ml_scores`` model (same model, features, refit schedule) plus
    the eight fundamental frames as extra features. ``refresh`` re-downloads
    the SEC filings behind them."""
    frames, fdiag = fundamentals(panel, execution_lag=execution_lag, refresh=refresh)
    scores, diag = ml_scores(panel, execution_lag=execution_lag, extra_features=frames)
    diag = dict(diag)
    diag["fundamentals_coverage_by_year"] = fdiag["coverage_by_year"]
    diag["fundamentals_missing_since_2010_06"] = fdiag["missing_since_2010_06"]
    return scores, diag


# ── v9 section C: deeper accounting (trials 197-199) ──────────────────────────

ACCOUNTING_SIGNALS = ("cbop", "fscore", "rd_to_mcap")
# v10 section B (trials 211-213): plain per-filing ratios, no market cap.
ACCOUNTING_V10_SIGNALS = ("gp_to_assets", "asset_growth", "accruals")
ACCOUNTING_PREV_FIELDS = (*PREV_FIELDS, "net_income", "gross_profit", "receivables", "inventory", "payables",
                          "assets_current", "liabilities_current", "lt_debt")
# The eight F-score points that come from the 10-K itself; the ninth (share
# issuance <= 0) is read from the v4 ``share_issuance`` frame.
FSCORE_FILING_POINTS = ("f_roa", "f_cfo", "f_droa", "f_accrual", "f_dlever", "f_dliquid", "f_dmargin",
                        "f_dturn")


def accounting_pit(records: pd.DataFrame) -> pd.DataFrame:
    """``point_in_time_records`` over the accounting columns, with the previous
    fiscal year's 10-K state of every field a year-over-year change needs."""
    rec = records.drop(columns=[c for c in ("ticker", "cik") if c in records])
    return point_in_time_records(rec, fields=ACCOUNTING_VALUE_FIELDS, prev_fields=ACCOUNTING_PREV_FIELDS)


def _col(pit: pd.DataFrame, name: str) -> np.ndarray:
    return pit[name].to_numpy(dtype=float) if name in pit else np.full(len(pit), np.nan)


def accounting_features(pit: pd.DataFrame) -> pd.DataFrame:
    """Per-filing CbOP, F-score points and R&D from ``accounting_pit`` output.

    "Δ" is the change from the previous fiscal year's 10-K (its ``prev_*``
    state). CbOP = (operating income + R&D − ΔAR − Δinventory + ΔAP) / assets,
    with a missing R&D or Δ term counted as 0 and operating income and assets
    required. An F-score point whose inputs are missing scores 0.

    v10 section B: ``gp_to_assets`` = gross profit / assets; ``asset_growth``
    = assets / previous fiscal year's 10-K assets − 1; ``accruals`` = (net
    income − CFO) / assets. Every input is required (no zero fill), and every
    denominator must be > 0.
    """
    cols = ["filed", "shares_now_basis", "cbop", "rd", *FSCORE_FILING_POINTS, "fscore_filing",
            *ACCOUNTING_V10_SIGNALS]
    if pit.empty:
        return pd.DataFrame(columns=cols)
    g = lambda name: _col(pit, name)  # noqa: E731

    def delta(name):
        return g(name) - g(f"prev_{name}")  # NaN unless both years are reported

    def zero(x):
        return np.where(np.isfinite(x), x, 0.0)

    num = g("operating_income") + zero(g("rd")) - zero(delta("receivables")) - zero(delta("inventory")) \
        + zero(delta("payables"))
    assets, prev_assets = g("assets"), g("prev_assets")
    roa, prev_roa = _ratio(g("net_income"), assets), _ratio(g("prev_net_income"), prev_assets)
    lever = _ratio(zero(g("lt_debt")), assets)
    prev_lever = _ratio(zero(g("prev_lt_debt")), prev_assets)
    liquid = _ratio(g("assets_current"), g("liabilities_current"))
    prev_liquid = _ratio(g("prev_assets_current"), g("prev_liabilities_current"))
    # gross_profit is GrossProfit, else revenue − cost of revenue (data/sec_fundamentals.py).
    margin = _ratio(g("gross_profit"), g("revenue"))
    prev_margin = _ratio(g("prev_gross_profit"), g("prev_revenue"))
    turn, prev_turn = _ratio(g("revenue"), assets), _ratio(g("prev_revenue"), prev_assets)
    with np.errstate(invalid="ignore"):
        points = {
            "f_roa": roa > 0,
            "f_cfo": g("cfo") > 0,
            "f_droa": (roa - prev_roa) > 0,
            "f_accrual": g("cfo") > g("net_income"),
            "f_dlever": (lever - prev_lever) < 0,
            "f_dliquid": (liquid - prev_liquid) > 0,
            "f_dmargin": (margin - prev_margin) > 0,
            "f_dturn": (turn - prev_turn) > 0,
        }
    out = pd.DataFrame({
        "filed": pd.to_datetime(pit["filed"]).to_numpy(),
        # For the market cap only; build_accounting_frames puts it on today's split basis.
        "shares_now_basis": g("shares_now_basis") if "shares_now_basis" in pit else g("shares"),
        "cbop": _ratio(num, assets),
        "rd": g("rd"),
        **{k: v.astype(float) for k, v in points.items()},
        "gp_to_assets": _ratio(g("gross_profit"), assets),
        "asset_growth": _ratio(assets, prev_assets) - 1.0,
        "accruals": _ratio(g("net_income") - g("cfo"), assets),
    })
    out["fscore_filing"] = out[list(FSCORE_FILING_POINTS)].sum(axis=1)
    return out[cols]


def build_accounting_frames(dates: pd.DatetimeIndex, columns, records: pd.DataFrame,
                            adj_close: pd.DataFrame, close_unadj: pd.DataFrame, splits: pd.DataFrame,
                            share_issuance: pd.DataFrame, max_stale_months: int = MAX_STALE_MONTHS,
                            ) -> dict[str, pd.DataFrame]:
    """Daily ``cbop``, ``fscore`` and ``rd_to_mcap`` frames (date x ticker).

    ``fscore`` = the eight 10-K points + 1 if the v4 ``share_issuance`` value
    is <= 0 (0 if missing); NaN where no fresh 10-K exists. ``rd_to_mcap`` is
    NaN unless R&D > 0. The v10 frames (``ACCOUNTING_V10_SIGNALS``) are the
    per-filing ratios of ``accounting_features`` held daily.
    """
    frames = {f: pd.DataFrame(np.nan, index=dates, columns=list(columns))
              for f in (*ACCOUNTING_SIGNALS, *ACCOUNTING_V10_SIGNALS)}
    if records.empty:
        return frames
    issuance = share_issuance.reindex(index=dates, columns=list(columns))
    for t, rec in records.groupby("ticker"):
        if t not in frames["cbop"].columns:
            continue
        pit = accounting_pit(rec)
        if not pit.empty:
            sp = splits[t] if t in splits.columns else pd.Series(dtype=float)
            s_cur = split_factor_after(sp, pd.to_datetime(pit["shares_date"]).fillna(pd.Timestamp("1900-01-01")))
            pit = pit.assign(shares_now_basis=pit["shares"].to_numpy(dtype=float) * s_cur.to_numpy())
        feats = accounting_features(pit)
        cu = close_unadj[t] if t in close_unadj.columns else None
        daily = _daily_state(dates, feats, adj_close[t], cu,
                             ("cbop", "rd", "fscore_filing", *ACCOUNTING_V10_SIGNALS), max_stale_months,
                             carry_missing=False)
        if daily is None:
            continue
        frames["cbop"][t] = daily["cbop"].to_numpy(dtype=float)
        issue_point = (issuance[t] <= 0).to_numpy(dtype=float)
        frames["fscore"][t] = (daily["fscore_filing"] + issue_point).to_numpy(dtype=float)
        rd = daily["rd"].where(daily["rd"] > 0)
        frames["rd_to_mcap"][t] = _ratio(rd, daily["mcap"])
        for k in ACCOUNTING_V10_SIGNALS:
            frames[k][t] = daily[k].to_numpy(dtype=float)
    return frames


@register_signal_provider("accounting")
def accounting(panel, execution_lag: int = 1, refresh: bool = False,
               **kw) -> tuple[dict[str, pd.DataFrame], dict]:
    """v9 section C frames (``cbop``, ``fscore``, ``rd_to_mcap``), the v10
    section B frames (``gp_to_assets``, ``asset_growth``, ``accruals``) and the
    v4 ``book_to_market`` frame, all date x ticker and point in time."""
    fund, _ = fundamentals(panel, execution_lag=execution_lag, refresh=refresh)
    c = panel.close
    tickers = [t for t in c.columns if t != "SPY"]
    # ``fundamentals`` has just re-downloaded the company facts and price actions
    # when refreshing: rebuild from those caches instead of fetching them twice.
    records = load_accounting(tickers, refresh=refresh, refetch=False)
    close_unadj, splits = load_price_actions(tickers, refresh=False)
    frames = build_accounting_frames(c.index, c.columns, records, c, close_unadj, splits,
                                     fund["share_issuance"])
    frames["book_to_market"] = fund["book_to_market"]
    valid = eligible_universe(panel)
    n_valid = valid.groupby(valid.index.year).sum().sum(axis=1).replace(0, np.nan)
    diag = {f"{k}_coverage_by_year": (frames[k].notna() & valid).groupby(valid.index.year).sum().sum(axis=1)
            / n_valid for k in (*ACCOUNTING_SIGNALS, *ACCOUNTING_V10_SIGNALS)}
    diag["tickers_with_filings"] = float(records["ticker"].nunique()) if not records.empty else 0.0
    return frames, diag
