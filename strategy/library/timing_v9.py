"""SPY timing rules of suite v9 (trials 200-204, docs/research/PREREGISTRATION_v9.md, section D).

- ``claims_timing``: 30% SPY when the 4-week average of initial jobless
  claims is >= 20% above its previous-52-week low, else 100%.
- ``yield_curve_timing``: 30% SPY for the 252 sessions after the 20-session
  average 10y-3m spread turns non-negative after >= 20 sessions below 0.
- ``cot_timing``: 100% SPY when speculators' E-mini S&P 500 net position /
  open interest is at or above its trailing-156-report 20th percentile, else 50%.
- ``lunar``: SPY on sessions within 7 calendar days of a new moon, T-bills otherwise.
- ``breadth_timing``: 100% SPY when >= 40% of eligible sp500_pit members close
  above their 200-session average, else 30%.

The rest is in T-bills. All trade only when the exposure changes. Publication
lags are applied by the providers (experiments/provider_timing_v9.py); the
moon calendar is known in advance and is planned with ``earn_days`` like
``turn_of_month``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategySignal, eligible, register_strategy
from .event_calendar import earn_days
from .market_timing import _single_asset_frame
from .vol_regime import _on_change

SYNODIC_MONTH = 29.530588853                       # days
NEW_MOON_ANCHOR = pd.Timestamp("2000-01-06 18:14")  # UTC


# ── rule helpers (pure functions, tested in tests/test_v9_timing.py) ─────────

def threshold_exposure(x: pd.Series, threshold: float, low: float, high_is_bad: bool) -> pd.Series:
    """``low`` when x is on the bad side of ``threshold`` (x >= t if high_is_bad, else x < t), else 1.0."""
    bad = x >= threshold if high_is_bad else x < threshold
    return pd.Series(np.where(bad, low, 1.0), index=x.index).where(x.notna())


def uninversion_triggers(spread: pd.Series, avg_window: int = 20, min_inverted: int = 20) -> pd.Series:
    """True on sessions where the ``avg_window``-session average spread is >= 0
    after having been < 0 on each of the previous ``min_inverted`` sessions."""
    avg = spread.rolling(avg_window, min_periods=avg_window).mean()
    neg = (avg < 0).astype(float).where(avg.notna())
    was_inverted = neg.shift(1).rolling(min_inverted, min_periods=min_inverted).sum() == min_inverted
    return (avg >= 0) & was_inverted


def curve_exposure(spread: pd.Series, avg_window: int = 20, min_inverted: int = 20,
                   hold: int = 252, low: float = 0.3) -> pd.Series:
    """``low`` on the trigger session and the next ``hold - 1`` sessions, else 1.0."""
    trig = uninversion_triggers(spread, avg_window, min_inverted).to_numpy()
    reduced = np.zeros(len(trig), dtype=bool)
    for i in np.flatnonzero(trig):
        reduced[i:i + hold] = True
    expo = pd.Series(np.where(reduced, low, 1.0), index=spread.index)
    started = spread.rolling(avg_window, min_periods=avg_window).mean().notna().cummax()
    return expo.where(started)


def new_moons(start, end) -> pd.DatetimeIndex:
    """Mean new-moon times (UTC) from the pre-registered synodic month and anchor."""
    span = pd.Timedelta(days=SYNODIC_MONTH)
    k0 = int(np.floor((pd.Timestamp(start) - NEW_MOON_ANCHOR) / span)) - 1
    k1 = int(np.ceil((pd.Timestamp(end) - NEW_MOON_ANCHOR) / span)) + 1
    return pd.DatetimeIndex([NEW_MOON_ANCHOR + k * span for k in range(k0, k1 + 1)])


def near_new_moon(dates: pd.DatetimeIndex, days: int = 7) -> np.ndarray:
    """True for calendar dates within ``days`` days of a new moon's UTC date."""
    dates = pd.DatetimeIndex(dates).normalize()
    if len(dates) == 0:
        return np.zeros(0, dtype=bool)
    moons = new_moons(dates.min(), dates.max()).normalize()
    pos = moons.searchsorted(dates)
    before = moons[np.clip(pos - 1, 0, len(moons) - 1)]
    after = moons[np.clip(pos, 0, len(moons) - 1)]
    gap = np.minimum(np.abs((dates - before).days), np.abs((after - dates).days))
    return np.asarray(gap <= days)


def breadth(panel, sma: int = 200) -> pd.Series:
    """Share of eligible members whose close is above their own ``sma``-session average."""
    close = panel.close
    above = close > close.rolling(sma, min_periods=sma).mean()
    ok = eligible(panel) & close.rolling(sma, min_periods=sma).mean().notna()
    n = ok.sum(axis=1)
    return ((above & ok).sum(axis=1) / n).where(n > 0)


# ── offline stand-ins (tests only): past SPY prices, lagged one session ──────

def _spy_ret(panel) -> pd.Series:
    return panel.close["SPY"].pct_change(fill_method=None)


def _fake_claims(panel) -> pd.Series:
    vol = _spy_ret(panel).rolling(21, min_periods=21).std()
    return (vol / vol.shift(5).rolling(250, min_periods=60).min() - 1.0).shift(1) / 5.0


def _fake_curve(panel) -> pd.Series:
    c = panel.close["SPY"]
    return (c / c.shift(63) - 1.0).shift(1) * 10.0


def _fake_cot(panel) -> pd.DataFrame:
    c = panel.close["SPY"]
    net = (c / c.shift(21) - 1.0).shift(1)
    pct = net.rolling(120, min_periods=120).apply(lambda a: float((a <= a[-1]).mean()), raw=True)
    return pd.DataFrame({"net": net, "pct": pct})


# ── strategies ───────────────────────────────────────────────────────────────

class _ExposureTiming(BaseStrategy):
    default_universe = "spy"
    grid: dict = {}

    def exposure(self, panel, inputs: dict) -> pd.Series:
        raise NotImplementedError

    def generate(self, panel, inputs=None) -> StrategySignal:
        asset = self.params["asset"]
        if asset not in panel.close.columns:
            raise ValueError(f"{type(self).__name__} needs {asset} in the panel")
        expo = self.exposure(panel, inputs or {}).reindex(panel.close.index)
        valid = expo.dropna()
        return StrategySignal(_single_asset_frame(panel, asset, _on_change(expo)),
                              diagnostics={"pct_full": float((valid == 1.0).mean()) if len(valid) else 0.0,
                                           "n_switches": float((valid != valid.shift(1)).iloc[1:].sum())})


@register_strategy("claims_timing")
class ClaimsTiming(_ExposureTiming):
    description = ("SPY 0.3 when the 4-week average of initial jobless claims (FRED ICSA, from its Thursday "
                   "release) is >= 20% above its minimum over the previous 52 weeks, else 1.0; trades on change "
                   "(pre-registered v9, trial 200).")
    reference = "Sahm (2019) 'Direct Stimulus Payments to Individuals' (the Sahm rule), Brookings"
    requires = ("jobless_claims",)
    defaults = {"asset": "SPY", "threshold": 0.20, "low_exposure": 0.3}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"jobless_claims": _fake_claims(panel)}

    def exposure(self, panel, inputs):
        x = pd.Series(inputs["jobless_claims"], dtype=float).reindex(panel.close.index)
        return threshold_exposure(x, self.params["threshold"], self.params["low_exposure"], high_is_bad=True)


@register_strategy("yield_curve_timing")
class YieldCurveTiming(_ExposureTiming):
    description = ("SPY 0.3 for the 252 sessions after the 20-session average 10y-3m Treasury spread (FRED "
                   "T10Y3M, lagged one session) turns >= 0 after >= 20 sessions below 0, else 1.0 "
                   "(pre-registered v9, trial 201).")
    reference = ("Estrella & Mishkin (1998) 'Predicting U.S. Recessions: Financial Variables as Leading "
                 "Indicators', Review of Economics and Statistics")
    requires = ("yield_curve",)
    defaults = {"asset": "SPY", "avg_window": 20, "min_inverted": 20, "hold": 252, "low_exposure": 0.3}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"yield_curve": _fake_curve(panel)}

    def exposure(self, panel, inputs):
        p = self.params
        spread = pd.Series(inputs["yield_curve"], dtype=float).reindex(panel.close.index)
        return curve_exposure(spread, p["avg_window"], p["min_inverted"], p["hold"], p["low_exposure"])


@register_strategy("cot_timing")
class COTTiming(_ExposureTiming):
    description = ("SPY 1.0 when the CFTC non-commercial net position / open interest in E-mini S&P 500 "
                   "futures is at or above the 20th percentile of its trailing 156 reports (usable after the "
                   "Friday release), else 0.5 (pre-registered v9, trial 202).")
    reference = ("Wang (2003) 'Investor Sentiment, Market Timing, and Futures Returns', Applied Financial "
                 "Economics")
    requires = ("cot_positioning",)
    defaults = {"asset": "SPY", "threshold": 0.2, "low_exposure": 0.5}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"cot_positioning": _fake_cot(panel)}

    def exposure(self, panel, inputs):
        pct = pd.Series(inputs["cot_positioning"]["pct"], dtype=float).reindex(panel.close.index)
        return threshold_exposure(pct, self.params["threshold"], self.params["low_exposure"], high_is_bad=False)


@register_strategy("lunar")
class Lunar(_ExposureTiming):
    description = ("Hold SPY on sessions within 7 calendar days of a new moon (mean synodic month from "
                   "2000-01-06 18:14 UTC), T-bills otherwise (pre-registered v9, trial 203).")
    reference = "Yuan, Zheng & Zhu (2006) 'Are Investors Moonstruck? Lunar Phases and Stock Returns', JEF"
    defaults = {"asset": "SPY", "window_days": 7}

    def exposure(self, panel, inputs):
        lag = int(inputs.get("execution_lag", 1))
        idx = panel.close.index
        # a target set at the close of t earns on the session after t+lag
        return pd.Series(near_new_moon(earn_days(idx, lag), self.params["window_days"]).astype(float),
                         index=idx)


@register_strategy("breadth_timing")
class BreadthTiming(_ExposureTiming):
    default_universe = "sp500_pit"
    description = ("SPY 1.0 when >= 40% of eligible S&P 500 members close above their own 200-session "
                   "average, else 0.3 SPY / 0.7 T-bills; trades SPY only (pre-registered v9, trial 204).")
    reference = "Zweig (1986) 'Winning on Wall Street'"
    defaults = {"asset": "SPY", "sma": 200, "threshold": 0.40, "low_exposure": 0.3}

    def exposure(self, panel, inputs):
        b = breadth(panel, self.params["sma"])
        return threshold_exposure(b, self.params["threshold"], self.params["low_exposure"], high_is_bad=False)
