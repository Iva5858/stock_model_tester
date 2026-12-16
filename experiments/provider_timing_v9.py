"""Signal providers for the suite v9 SPY timing rules (trials 200-202).

- ``jobless_claims``: x = 4-week average of initial claims (FRED ``ICSA``) /
  its minimum over the previous 52 weeks - 1, on the panel's sessions. The
  week ending Saturday S is usable from the first session on or after S + 5
  days (the Thursday release).
- ``yield_curve``: the 10-year minus 3-month Treasury spread (FRED
  ``T10Y3M``) with a one-session publication lag.
- ``cot_positioning``: the CFTC legacy COT non-commercial net position /
  open interest in E-mini S&P 500 futures, and its percentile rank within
  the trailing 156 reports. A report is usable from the first session after
  its release date (normally the Friday after the Tuesday report date).

Rules: docs/research/PREREGISTRATION_v9.md, section D.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.cftc_cot import EMINI_SP500, load_cot
from data.macro import load_fred_series
from experiments.provider_macro import align_lagged
from experiments.providers import register_signal_provider


def _align_on(values: pd.Series, usable: pd.DatetimeIndex, index: pd.DatetimeIndex,
              side: str) -> pd.Series:
    """Place ``values`` on the first session of ``index`` at or after (side
    "left") or strictly after (side "right") each usable date; the latest
    value wins when several land on one session; forward-filled."""
    out = pd.Series(np.nan, index=index, dtype=float)
    if len(values) == 0 or len(index) == 0:
        return out
    pos = index.searchsorted(pd.DatetimeIndex(usable), side=side)
    keep = pos < len(index)
    mapped = pd.Series(np.asarray(values, dtype=float)[keep], index=pos[keep])
    mapped = mapped[~mapped.index.duplicated(keep="last")]
    out.iloc[mapped.index.to_numpy()] = mapped.to_numpy()
    return out.ffill()


# ── jobless claims (trial 200) ───────────────────────────────────────────────

def claims_signal(weekly: pd.Series, avg_weeks: int = 4, min_weeks: int = 52) -> pd.Series:
    """x = 4-week average / min of that average over the previous 52 weeks - 1."""
    w = weekly.dropna().sort_index().astype(float)
    ma = w.rolling(avg_weeks, min_periods=avg_weeks).mean()
    low = ma.shift(1).rolling(min_weeks, min_periods=min_weeks).min()
    return ma / low - 1.0


def align_claims(weekly_signal: pd.Series, index: pd.DatetimeIndex,
                 release_days: int = 5) -> pd.Series:
    """Week ending Saturday S: usable from the first session on or after S + 5 days."""
    s = weekly_signal.dropna()
    return _align_on(s, s.index + pd.Timedelta(days=release_days), index, side="left")


@register_signal_provider("jobless_claims")
def jobless_claims(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    raw = load_fred_series("ICSA", refresh=refresh)
    x = align_claims(claims_signal(raw), panel.close.index)
    first = x.first_valid_index()
    return x, {"claims_first_obs_year": float(raw.dropna().index[0].year),
               "claims_first_usable_year": float(first.year) if first is not None else float("nan"),
               "claims_coverage": float(x.notna().mean()) if len(x) else 0.0}


# ── yield curve (trial 201) ──────────────────────────────────────────────────

@register_signal_provider("yield_curve")
def yield_curve(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    raw = load_fred_series("T10Y3M", refresh=refresh)
    out = align_lagged(raw, panel.close.index, ffill_limit=5)
    first = out.first_valid_index()
    return out, {"curve_first_obs_year": float(raw.dropna().index[0].year),
                 "curve_first_usable_year": float(first.year) if first is not None else float("nan"),
                 "curve_coverage": float(out.notna().mean()) if len(out) else 0.0}


# ── COT positioning (trial 202) ──────────────────────────────────────────────

def trailing_percentile(x: pd.Series, window: int = 156) -> pd.Series:
    """Share of the trailing ``window`` values (current included) that are <= the current one."""
    return x.rolling(window, min_periods=window).apply(lambda a: float((a <= a[-1]).mean()), raw=True)


def cot_signal(reports: pd.DataFrame, window: int = 156) -> pd.DataFrame:
    """Per report: net = (non-commercial long - short) / open interest and its trailing percentile."""
    net = (reports["noncomm_long"] - reports["noncomm_short"]) / reports["open_interest"]
    out = pd.DataFrame({"net": net, "pct": trailing_percentile(net, window)})
    out["release_date"] = reports["release_date"]
    return out


def align_cot(signal: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Each report usable from the first session strictly after its release date."""
    sig = signal.sort_index()
    return pd.DataFrame({c: _align_on(sig[c], sig["release_date"], index, side="right")
                         for c in ("net", "pct")})


@register_signal_provider("cot_positioning")
def cot_positioning(panel, execution_lag: int = 1, refresh: bool = False, **kw):
    reports = load_cot(EMINI_SP500, refresh=refresh)
    out = align_cot(cot_signal(reports), panel.close.index)
    first = out["pct"].first_valid_index()
    return out, {"cot_first_report_year": float(reports.index[0].year),
                 "cot_first_usable_year": float(first.year) if first is not None else float("nan"),
                 "cot_n_reports": float(len(reports))}
