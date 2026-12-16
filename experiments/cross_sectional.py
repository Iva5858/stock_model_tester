"""Cross-sectional ML signal: walk-forward stock ranking with gradient boosting.

Instead of forecasting one stock's next return from its own past (which
Goyal & Welch 2008 and this project's own v1 results show does not beat the
historical mean), this ranks ~500 stocks against each other each month.
Relative forecasts cancel out market noise, which is why cross-sectional ML
works where single-asset timing does not (Gu, Kelly & Xiu 2020, "Empirical
Asset Pricing via Machine Learning", RFS).

Protocol
--------
* Features are computed from data up to the close of each rebalance date
  and rank-normalised across stocks on that date.
* The label is the stock's cross-sectional rank of its forward 21-day
  return, measured from the day the trade can actually happen
  (``execution_lag`` days later).
* Expanding-window walk-forward: the model is refit every January using
  only rows whose labels were fully observed before the refit date
  (purged), then scores each month of that year.

Signal providers are registered with ``@register_signal_provider`` so a
strategy can declare ``requires = ("ml_scores",)`` and the CLI supplies it.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from models import get_model_class

logger = logging.getLogger(__name__)

from experiments.providers import get_signal_provider, register_signal_provider  # noqa: F401,E402


def _first_day_of_month(index: pd.DatetimeIndex) -> pd.Series:
    key = pd.Series(index.month + 100 * index.year, index=index)
    flag = key != key.shift(1)
    flag.iloc[0] = False
    return flag


def build_feature_panel(panel, valid: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Daily date x ticker feature frames, each using only past data."""
    c = panel.close
    r = panel.returns("cc")
    mkt = r["SPY"] if "SPY" in r.columns else r.mean(axis=1)
    dv = (c * panel.volume)
    m_var = mkt.rolling(252, min_periods=126).var()
    beta = r.rolling(252, min_periods=126).cov(mkt).div(m_var, axis=0)
    resid = r - beta.shift(1).mul(mkt, axis=0)
    rs = resid.shift(21)
    sector = pd.Series(panel.sectors).reindex(c.columns).fillna("NA")
    mom_12_1 = c.shift(21) / c.shift(252) - 1
    sector_mom = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    for _, members in sector.groupby(sector).groups.items():
        cols = list(members)
        med = mom_12_1[cols].where(valid[cols]).median(axis=1)
        sector_mom[cols] = np.repeat(med.to_numpy()[:, None], len(cols), axis=1)

    feats = {
        "mom_1m": c / c.shift(21) - 1,
        "mom_3m": c / c.shift(63) - 1,
        "mom_6m": c.shift(21) / c.shift(126) - 1,
        "mom_12_1": mom_12_1,
        "mom_12_1_vs_sector": mom_12_1 - sector_mom,
        "sector_mom": sector_mom,
        "rev_5d": c / c.shift(5) - 1,
        "resid_mom": rs.rolling(231, min_periods=180).mean() / rs.rolling(231, min_periods=180).std(),
        "vol_1m": r.rolling(21, min_periods=15).std(),
        "vol_12m": r.rolling(252, min_periods=200).std(),
        "idio_vol_3m": resid.rolling(63, min_periods=45).std(),
        "beta": beta,
        "high_52w": c / c.rolling(252, min_periods=200).max(),
        "max_ret_1m": r.rolling(21, min_periods=15).max(),
        "skew_3m": r.rolling(63, min_periods=45).skew(),
        "log_dollar_vol": np.log(dv.rolling(63, min_periods=40).median().where(lambda x: x > 0)),
        "amihud": (r.abs() / dv.where(dv > 0)).rolling(21, min_periods=15).mean(),
        "volume_trend": panel.volume.rolling(21, min_periods=15).mean()
        / panel.volume.rolling(252, min_periods=200).mean(),
    }
    return feats


def _xs_rank(df: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    return df.where(valid).rank(axis=1, pct=True) - 0.5


def eligible_universe(panel, min_history: int = 252) -> pd.DataFrame:
    """Index members with at least ~a year of prices (same rule as the strategies)."""
    hist = panel.close.notna().rolling(min_history, min_periods=min_history).sum() >= min_history * 0.95
    return panel.membership & hist & panel.close.notna()


@register_signal_provider("ml_scores")
def ml_scores(panel, execution_lag: int = 1, model: str = "LightGBM",
              model_params: dict | None = None, horizon: int = 21, first_test_year: int = 2006,
              min_train_months: int = 36,
              extra_features: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, dict]:
    """Walk-forward cross-sectional scores on the first trading day of each month.

    Returns (scores, diagnostics). ``scores`` is date x ticker, NaN except on
    scoring dates. Diagnostics include the monthly out-of-sample rank IC.
    """
    params = model_params or {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
                              "max_depth": 4, "random_state": 42}
    c = panel.close
    valid = eligible_universe(panel)
    feats = build_feature_panel(panel, valid)
    for k, v in (extra_features or {}).items():
        feats[k] = v.reindex(index=c.index, columns=c.columns)
    names = list(feats)
    dates = c.index
    rebal = dates[_first_day_of_month(dates).to_numpy()]

    # Label: forward return over the holding period that execution allows.
    start = c.shift(-execution_lag)
    fwd = c.shift(-(execution_lag + horizon)) / start - 1.0
    label_end = pd.Series(dates, index=dates).shift(-(execution_lag + horizon))

    rows = []
    for d in rebal:
        v = valid.loc[d]
        if v.sum() < 50:
            continue
        X = np.column_stack([_xs_rank(feats[f].loc[[d]], valid.loc[[d]]).iloc[0].to_numpy() for f in names])
        y = (fwd.loc[d].where(v).rank(pct=True) - 0.5).to_numpy()
        keep = v.to_numpy() & np.isfinite(X).sum(axis=1).astype(bool)
        rows.append((d, label_end.loc[d], c.columns[keep], X[keep], y[keep]))

    scores = pd.DataFrame(np.nan, index=dates, columns=c.columns)
    ic = {}
    importances = []
    ModelClass = get_model_class(model)
    years = sorted({d.year for d, *_ in rows if d.year >= first_test_year})
    for yr in years:
        refit_date = pd.Timestamp(f"{yr}-01-01")
        # Purge: only rows whose label window closed before the refit date.
        train = [(X, y) for d, end, _, X, y in rows if pd.notna(end) and end < refit_date]
        if len(train) < min_train_months:
            continue
        Xtr = np.vstack([X for X, _ in train])
        ytr = np.concatenate([y for _, y in train])
        ok = np.isfinite(ytr)
        Xtr = np.nan_to_num(Xtr[ok], nan=0.0)
        mdl = ModelClass(**params)
        mdl.fit(Xtr, ytr[ok])
        inner = getattr(mdl, "_model", None)
        if inner is not None and hasattr(inner, "feature_importances_"):
            importances.append(pd.Series(inner.feature_importances_, index=names, name=yr))
        for d, end, tick, X, y in rows:
            if d.year != yr:
                continue
            pred = mdl.predict(np.nan_to_num(X, nan=0.0))
            scores.loc[d, tick] = pred
            fin = np.isfinite(y)
            if fin.sum() > 30:
                ic[d] = float(pd.Series(pred[fin]).corr(pd.Series(y[fin]), method="spearman"))
        logger.info("ml_scores: fitted %d on %d rows", yr, len(ytr))

    ic_s = pd.Series(ic, dtype=float).sort_index()
    diag = {
        "monthly_rank_ic": ic_s,
        "mean_rank_ic": float(ic_s.mean()) if len(ic_s) else float("nan"),
        "ic_t_stat": float(ic_s.mean() / ic_s.std(ddof=1) * np.sqrt(len(ic_s))) if len(ic_s) > 2 else float("nan"),
        "feature_importance": pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
        if importances else pd.Series(dtype=float),
    }
    return scores, diag
