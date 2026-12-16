"""Performance statistics for strategy return series.

Every function takes plain pandas/numpy return series (per period, decimal),
so the module has no dependency on the rest of the project.

Statistical references
----------------------
- Probabilistic Sharpe Ratio: Bailey & López de Prado (2012), "The Sharpe
  Ratio Efficient Frontier", J. of Risk 15(2).
- Deflated Sharpe Ratio: Bailey & López de Prado (2014), "The Deflated
  Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and
  Non-Normality", J. of Portfolio Management 40(5).
- Stationary bootstrap: Politis & Romano (1994), JASA 89(428).
- HAC standard errors: Newey & West (1987); lag rule from Newey & West (1994).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# ── Basic statistics ─────────────────────────────────────────────────────────

def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def sharpe(excess: pd.Series | np.ndarray, periods: int = 252) -> float:
    """Annualised Sharpe ratio of an excess-return series."""
    a = _clean(excess)
    if len(a) < 2:
        return float("nan")
    sd = a.std(ddof=1)
    return float(a.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def sortino(excess, periods: int = 252) -> float:
    a = _clean(excess)
    if len(a) < 2:
        return float("nan")
    downside = np.sqrt(np.mean(np.minimum(a, 0.0) ** 2))
    return float(a.mean() / downside * math.sqrt(periods)) if downside > 0 else float("nan")


def cagr(returns, periods: int = 252) -> float:
    a = _clean(returns)
    if len(a) == 0:
        return float("nan")
    growth = float(np.prod(1.0 + a))
    if growth <= 0:
        return -1.0
    return growth ** (periods / len(a)) - 1.0


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min()) if len(returns) else float("nan")


def max_drawdown_duration(returns: pd.Series) -> int:
    """Longest run of periods spent below a previous equity peak."""
    under = (drawdown_series(returns) < 0).to_numpy()
    longest = run = 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return int(longest)


# ── Sharpe-ratio inference ───────────────────────────────────────────────────

def _moments(excess) -> tuple[float, int, float, float]:
    a = _clean(excess)
    n = len(a)
    sd = a.std(ddof=1) if n > 1 else float("nan")
    sr = a.mean() / sd if sd and sd > 0 else float("nan")
    skew = float(stats.skew(a)) if n > 2 else 0.0
    kurt = float(stats.kurtosis(a, fisher=False)) if n > 3 else 3.0
    return float(sr), n, skew, kurt


def _sr_std(sr: float, n: int, skew: float, kurt: float) -> float:
    """Standard error of a per-period Sharpe estimate under non-normal returns."""
    return math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2, 1e-12) / max(n - 1, 1))


def probabilistic_sharpe_ratio(excess, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > sr_benchmark), adjusting for sample length, skew and
    fat tails. ``sr_benchmark`` is per period (not annualised)."""
    sr, n, skew, kurt = _moments(excess)
    if not np.isfinite(sr) or n < 3:
        return float("nan")
    return float(stats.norm.cdf((sr - sr_benchmark) / _sr_std(sr, n, skew, kurt)))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` skill-less
    strategies whose Sharpe estimates have variance ``sr_variance``
    (Bailey & López de Prado 2014, eq. 4)."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(excess, trial_sharpes: list[float] | np.ndarray,
                          n_trials: int | None = None) -> float:
    """Probability that the strategy's true Sharpe beats the best Sharpe one
    would expect from ``n_trials`` skill-less backtests.

    ``trial_sharpes`` are the per-period Sharpe ratios of every configuration
    that was tried (they set the variance of the null). ``n_trials`` defaults
    to their count; pass a larger number when more variants were tried than
    you have return series for.
    """
    trials = _clean(trial_sharpes)
    n_trials = int(n_trials or len(trials))
    var = float(np.var(trials, ddof=1)) if len(trials) > 1 else 0.0
    return probabilistic_sharpe_ratio(excess, expected_max_sharpe(n_trials, var))


def minimum_track_record_length(excess, sr_benchmark: float = 0.0,
                                confidence: float = 0.95) -> float:
    """Periods of data needed to be ``confidence`` sure Sharpe > benchmark."""
    sr, n, skew, kurt = _moments(excess)
    if not np.isfinite(sr) or sr <= sr_benchmark:
        return float("inf")
    z = stats.norm.ppf(confidence)
    return float(1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) * (z / (sr - sr_benchmark)) ** 2)


def stationary_bootstrap_sharpe_ci(excess, periods: int = 252, mean_block: int = 21,
                                   n_boot: int = 2000, alpha: float = 0.05,
                                   seed: int = 0) -> tuple[float, float]:
    """Politis-Romano stationary-bootstrap confidence interval for the
    annualised Sharpe ratio. Resampling blocks of geometric length keeps
    volatility clustering and autocorrelation that an iid bootstrap drops."""
    a = _clean(excess)
    n = len(a)
    if n < 30:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    srs = []
    for chunk in range(0, n_boot, 200):  # chunked to bound memory on long samples
        b = min(200, n_boot - chunk)
        starts = rng.integers(0, n, size=(b, n), dtype=np.int32)
        new_block = rng.random((b, n)) < p
        new_block[:, 0] = True
        # Index where the current block began; offset counts steps into it.
        first = np.maximum.accumulate(np.where(new_block, np.arange(n), 0), axis=1)
        offset = np.arange(n)[None, :] - first
        start_of_block = np.take_along_axis(starts, first, axis=1)
        idx = (start_of_block + offset) % n
        samples = a[idx]
        sds = samples.std(axis=1, ddof=1)
        srs.append(np.where(sds > 0, samples.mean(axis=1) / np.where(sds > 0, sds, 1), np.nan))
    srs = np.concatenate(srs) * math.sqrt(periods)
    lo, hi = np.nanpercentile(srs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ── Regressions ──────────────────────────────────────────────────────────────

def _nw_lags(n: int) -> int:
    return max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


FF6_FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]   # Fama-French 5 + momentum


def factor_regression(excess: pd.Series, factors: pd.DataFrame, periods: int = 252) -> dict:
    """OLS of strategy excess returns on factor returns with Newey-West HAC
    standard errors. Returns annualised alpha, its t-stat, betas and R²."""
    import statsmodels.api as sm

    df = pd.concat([excess.rename("y"), factors], axis=1, join="inner").dropna()
    if len(df) < 60:
        return {}
    X = sm.add_constant(df[factors.columns])
    fit = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": _nw_lags(len(df))})
    out = {
        "alpha_ann": float(fit.params["const"] * periods),
        "alpha_t": float(fit.tvalues["const"]),
        "r2": float(fit.rsquared),
        "n_obs": int(len(df)),
    }
    for col in factors.columns:
        out[f"beta_{col}"] = float(fit.params[col])
        out[f"t_{col}"] = float(fit.tvalues[col])
    return out


# ── Summary ──────────────────────────────────────────────────────────────────

def performance_summary(returns: pd.Series, rf: pd.Series | None = None,
                        benchmark: pd.Series | None = None,
                        turnover: pd.Series | None = None,
                        gross_exposure: pd.Series | None = None,
                        periods: int = 252, bootstrap: bool = True) -> dict:
    """Headline statistics for one return series.

    ``returns`` are total portfolio returns (cash earns ``rf``); Sharpe,
    Sortino, PSR and alpha are computed on ``returns - rf``.
    """
    r = returns.dropna()
    rf_al = rf.reindex(r.index).fillna(0.0) if rf is not None else pd.Series(0.0, index=r.index)
    ex = r - rf_al
    sr_ann = sharpe(ex, periods)
    vol = float(r.std(ddof=1) * math.sqrt(periods)) if len(r) > 1 else float("nan")
    mdd = max_drawdown(r)
    g = cagr(r, periods)
    out = {
        "start": str(r.index[0].date()) if len(r) else None,
        "end": str(r.index[-1].date()) if len(r) else None,
        "n_days": int(len(r)),
        "cagr": g,
        "ann_vol": vol,
        "sharpe": sr_ann,
        "sortino": sortino(ex, periods),
        "max_drawdown": mdd,
        "max_dd_duration_days": max_drawdown_duration(r),
        "calmar": float(g / abs(mdd)) if mdd < 0 else float("nan"),
        "hit_rate": float((r > 0).mean()) if len(r) else float("nan"),
        "skew": float(stats.skew(r)) if len(r) > 2 else float("nan"),
        "excess_kurtosis": float(stats.kurtosis(r)) if len(r) > 3 else float("nan"),
        "psr_0": probabilistic_sharpe_ratio(ex),
        "sharpe_t_stat": float(sr_ann / math.sqrt(periods) * math.sqrt(len(ex))) if np.isfinite(sr_ann) else float("nan"),
        "worst_month": float(((1 + r).resample("ME").prod() - 1).min()) if len(r) > 21 else float("nan"),
    }
    if bootstrap:
        lo, hi = stationary_bootstrap_sharpe_ci(ex, periods)
        out["sharpe_ci95_lo"], out["sharpe_ci95_hi"] = lo, hi
    if turnover is not None:
        out["annual_turnover"] = float(turnover.reindex(r.index).fillna(0).mean() * periods)
    if gross_exposure is not None:
        out["avg_gross_exposure"] = float(gross_exposure.reindex(r.index).mean())
    if benchmark is not None:
        b = benchmark.reindex(r.index)
        bex = (b - rf_al).rename("mkt")
        reg = factor_regression(ex, bex.to_frame(), periods)
        if reg:
            out["beta"] = reg["beta_mkt"]
            out["alpha_ann"] = reg["alpha_ann"]
            out["alpha_t"] = reg["alpha_t"]
        out["corr_benchmark"] = float(r.corr(b))
        active = (r - b).dropna()
        te = float(active.std(ddof=1) * math.sqrt(periods)) if len(active) > 1 else float("nan")
        out["information_ratio"] = float(active.mean() * periods / te) if te and te > 0 else float("nan")
    return out
