"""Calendar and event strategies (suite v4, pre-registered rules).

These strategies plan trades ahead of known dates (FOMC meetings, month
boundaries). Planning against an exchange-holiday calendar is not
look-ahead: the calendar is public in advance. The signals themselves only
use data through the close of the decision date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import CustomBusinessDay

from .base import (BaseStrategy, StrategySignal, eligible, quantile_weights, register_strategy)
from .market_timing import NYSECalendar, _single_asset_frame


def _calendar(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.date_range(index[0] - pd.Timedelta(days=10), index[-1] + pd.Timedelta(days=60),
                         freq=CustomBusinessDay(calendar=NYSECalendar()))


def earn_days(index: pd.DatetimeIndex, lag: int) -> pd.DatetimeIndex:
    """For a target set at the close of each date, the first session it earns
    on (trade at close t+lag, earn from the next session)."""
    cal = _calendar(index)
    pos = cal.searchsorted(index)
    return cal[np.clip(pos + lag + 1, 0, len(cal) - 1)]


def month_start_plan(index: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Dates on which to set a target so that it is held over exactly the next
    calendar month; value = that month as a Period (NaN elsewhere)."""
    cal = _calendar(index)
    ed = earn_days(index, lag)
    cal_s = pd.Series(cal, index=cal)
    first_of_month = cal_s.groupby(cal_s.dt.to_period("M")).transform("min")
    is_first = pd.Series(ed == first_of_month.reindex(ed).to_numpy(), index=index)
    plan = pd.Series(pd.PeriodIndex(ed, freq="M"), index=index).where(is_first)
    return plan


def _monthly_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Calendar-month returns (period index), from month-end closes."""
    me = close.groupby(close.index.to_period("M")).last()
    return me.pct_change(fill_method=None)


@register_strategy("fomc_drift")
class FOMCDrift(BaseStrategy):
    default_universe = "spy"
    description = "Hold SPY only on scheduled FOMC announcement days (close before → close of the day); T-bills otherwise."
    reference = "Lucca & Moench (2015) 'The Pre-FOMC Announcement Drift', J. of Finance"
    requires = ("fomc_days",)
    defaults = {"asset": "SPY"}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        idx = panel.close.index
        return {"fomc_days": pd.bdate_range(idx[0], idx[-1] + pd.Timedelta(days=120), freq="33B")}

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        lag = int(inputs.get("execution_lag", 1))
        days = pd.DatetimeIndex(inputs["fomc_days"])
        idx = panel.close.index
        hold = pd.Series(earn_days(idx, lag).isin(days).astype(float), index=idx)
        w = hold.where(hold != hold.shift(1))
        w.iloc[0] = hold.iloc[0]
        return StrategySignal(_single_asset_frame(panel, self.params["asset"], w),
                              diagnostics={"days_invested_per_year": float(hold.mean() * 252)})


def _month_book(panel, plan: pd.Series, score_for_month, quantile: float, long_short: bool,
                valid: pd.DataFrame) -> pd.DataFrame:
    targets = pd.DataFrame(np.nan, index=panel.close.index, columns=panel.close.columns)
    for t, month in plan.dropna().items():
        score = score_for_month(t, month)
        if score is None:
            continue
        row = quantile_weights(score.to_frame(t).T, valid.loc[[t]], quantile=quantile,
                               long_short=long_short)
        targets.loc[t] = row.iloc[0]
    return targets


@register_strategy("seasonality")
class Seasonality(BaseStrategy):
    description = ("Buy the stocks with the highest average return in the coming calendar month over the "
                   "previous 20 years (≥ 5 required); held exactly over the month.")
    reference = "Heston & Sadka (2008) 'Seasonality in the Cross-Section of Stock Returns', J. of Financial Economics"
    defaults = {"years": 20, "min_years": 5, "quantile": 0.1, "long_short": False}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        lag = int((inputs or {}).get("execution_lag", 1))
        plan = month_start_plan(panel.close.index, lag)
        mret = _monthly_returns(panel.close)
        valid = eligible(panel)

        def score(t, month):
            # Same calendar month in earlier years only: all fully observed before t.
            past = mret[(mret.index.month == month.month) & (mret.index.year < month.year)
                        & (mret.index.year >= month.year - p["years"])]
            past = past[past.index.to_timestamp(how="end") < t]
            n = past.notna().sum()
            return past.mean().where(n >= p["min_years"])

        targets = _month_book(panel, plan, score, p["quantile"], p["long_short"], valid)
        return StrategySignal(targets)


@register_strategy("seasonality_ls")
class SeasonalityLS(Seasonality):
    description = "Seasonality, long top decile and short bottom decile; dollar neutral."
    defaults = {"years": 20, "min_years": 5, "quantile": 0.1, "long_short": True}


@register_strategy("dividend_month")
class DividendMonth(BaseStrategy):
    description = ("Hold stocks predicted to go ex-dividend in the coming month (an ex-dividend 3, 6, 9 or "
                   "12 months earlier); equal weight, held exactly over the month.")
    reference = "Hartzmark & Solomon (2013) 'The Dividend Month Premium', J. of Financial Economics"
    requires = ("dividend_events",)
    defaults = {"long_short": False}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        idx = panel.close.index
        ev = pd.DataFrame(False, index=idx, columns=panel.close.columns)
        for i, col in enumerate(panel.close.columns):
            if i % 2 == 0 and col != "SPY":
                months = idx.month
                hit = (months % 3 == i % 3) & (idx.day >= 10) & (idx.day <= 12)
                ev.loc[hit, col] = True
        return {"dividend_events": ev}

    def generate(self, panel, inputs=None) -> StrategySignal:
        inputs = inputs or {}
        lag = int(inputs.get("execution_lag", 1))
        ev = inputs["dividend_events"].reindex(columns=panel.close.columns, fill_value=False)
        ev = ev.loc[:panel.close.index[-1]]
        by_month = ev.groupby(ev.index.to_period("M")).any()
        plan = month_start_plan(panel.close.index, lag)
        valid = eligible(panel)
        targets = pd.DataFrame(np.nan, index=panel.close.index, columns=panel.close.columns)
        for t, month in plan.dropna().items():
            lags = [month - k for k in (3, 6, 9, 12)]
            known = by_month.reindex([m for m in lags if m.to_timestamp(how="end") < t])
            predicted = known.any() & valid.loc[t]
            payers_window = by_month[(by_month.index >= month - 12) & (by_month.index <= month - 2)]
            payers = payers_window.any() & valid.loc[t]
            row = pd.Series(0.0, index=panel.close.columns)
            n_long = int(predicted.sum())
            if n_long:
                row[predicted] = (0.5 if self.params["long_short"] else 1.0) / n_long
            if self.params["long_short"]:
                shorts = payers & ~predicted
                if shorts.sum():
                    row[shorts] = -0.5 / int(shorts.sum())
            targets.loc[t] = row
        return StrategySignal(targets)


@register_strategy("dividend_month_ls")
class DividendMonthLS(DividendMonth):
    description = "Long predicted dividend payers this month, short payers not predicted to pay; dollar neutral."
    defaults = {"long_short": True}
