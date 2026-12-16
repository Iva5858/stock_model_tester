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

from data.sec_fundamentals import (load_fundamentals, load_price_actions, point_in_time_records,
                                   split_factor_after)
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


def daily_features(dates: pd.DatetimeIndex, feats: pd.DataFrame, adj_close: pd.Series,
                   close_unadj: pd.Series, max_stale_months: int = MAX_STALE_MONTHS) -> dict[str, pd.Series]:
    """Expand one ticker's per-filing features to a daily point-in-time series."""
    n = len(dates)
    empty = {f: pd.Series(np.nan, index=dates) for f in FEATURES}
    if feats.empty:
        return empty
    pos = _available_from(dates, feats["filed"])
    f = feats.assign(_pos=pos)
    f = f[f["_pos"] < n].groupby("_pos").last()  # same first session: latest filing wins
    if f.empty:
        return empty
    idx = dates[f.index.to_numpy()]

    adj = adj_close.reindex(dates).ffill()
    unadj = close_unadj.reindex(dates).ffill() if close_unadj is not None else pd.Series(np.nan, index=dates)
    # mcap_t = shares (today's split basis) x Yahoo Close_f (today's split basis) x adj_t / adj_f
    k = f["shares_now_basis"].to_numpy() * unadj.iloc[f.index].to_numpy() / adj.iloc[f.index].to_numpy()
    mcap_ref = k * adj.iloc[f.index].to_numpy()
    k = np.where(np.isfinite(k) & (mcap_ref >= MIN_MCAP) & (mcap_ref <= MAX_MCAP), k, np.nan)

    ev = pd.DataFrame({c: f[c].to_numpy() for c in
                       ("gross_profitability", "roa", "accruals", "asset_growth", "share_issuance",
                        "sales_growth", "equity", "net_income")}, index=idx)
    ev["k"] = k
    ev["filed"] = pd.to_datetime(f["filed"]).to_numpy()
    daily = ev.reindex(dates).ffill()
    fresh = dates.values <= (daily["filed"] + pd.DateOffset(months=max_stale_months)).values
    daily = daily.where(pd.Series(fresh, index=dates), axis=0)

    mcap = daily["k"] * adj
    out = {c: daily[c] for c in ("gross_profitability", "roa", "accruals", "asset_growth",
                                 "share_issuance", "sales_growth")}
    out["book_to_market"] = pd.Series(_ratio(daily["equity"], mcap), index=dates)
    out["earnings_yield"] = pd.Series(_ratio(daily["net_income"], mcap), index=dates)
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
