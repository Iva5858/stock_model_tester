"""Strategies on point-in-time SEC fundamentals (pre-registered rows 3a / 3b
of ``docs/research/PREREGISTRATION_v4.md``).

The fundamentals themselves are built in ``experiments/provider_fundamentals.py``
(values usable from the first session after each 10-K's EDGAR filing date);
these classes only turn them into books. ``magic_formula`` is pre-registered
in ``docs/research/PREREGISTRATION_v8.md`` (trial 188).
"""
from __future__ import annotations

import pandas as pd

from .base import (BaseStrategy, StrategySignal, eligible, hold_monthly, quantile_weights, rebalance_mask,
                   register_strategy, sparse_targets, without)
from .cross_sectional import _book


def _synthetic_fundamentals(panel) -> dict[str, pd.DataFrame]:
    """Offline stand-ins: slow, monthly-updated frames from past prices only."""
    c = panel.close
    base = {
        "gross_profitability": c.shift(63) / c.shift(126),
        "roa": c / c.shift(42),
        "accruals": -(c / c.shift(21)),
        "asset_growth": c.shift(21) / c.shift(252),
        "share_issuance": c.pct_change(fill_method=None).rolling(63, min_periods=40).std(),
        "book_to_market": c.shift(126) / c,
        "earnings_yield": c.shift(252) / c,
        "sales_growth": c / c.shift(126),
    }
    return {k: hold_monthly(v, c.index) for k, v in base.items()}


@register_strategy("ml_ranker_fund")
class MLRankerFund(BaseStrategy):
    description = ("The v3 ml_ranker gradient-boosted cross-sectional model (same features, model and "
                   "yearly refit) plus 8 point-in-time 10-K fundamentals (gross profitability, ROA, "
                   "accruals, asset growth, share issuance, book-to-market, earnings yield, sales "
                   "growth); long the top decile, monthly.")
    reference = ("Gu, Kelly & Xiu (2020) 'Empirical Asset Pricing via Machine Learning', RFS; "
                 "Novy-Marx (2013); Fama & French (2015); Cooper, Gulen & Schill (2008); "
                 "Pontiff & Woodgate (2008)")
    default_universe = "sp500_pit"
    requires = ("ml_scores_fund",)
    defaults = {"quantile": 0.1, "long_short": False}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        mask = rebalance_mask(panel.close.index, "M")
        return {"ml_scores_fund": (panel.close / panel.close.shift(42) - 1).where(mask, axis=0)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "ml_scores_fund" not in inputs:
            raise ValueError("ml_ranker_fund needs inputs['ml_scores_fund'] from "
                             "experiments.provider_fundamentals")
        scores = inputs["ml_scores_fund"]
        valid = eligible(panel) & scores.notna()
        w = quantile_weights(scores, valid, quantile=self.params["quantile"],
                             long_short=self.params["long_short"])
        mask = rebalance_mask(panel.close.index, "M") & (scores.notna().sum(axis=1) > 0)
        return StrategySignal(sparse_targets(w, mask))


def quality_value_score(fund: dict[str, pd.DataFrame], valid: pd.DataFrame) -> pd.DataFrame:
    """Average cross-sectional percentile rank of gross profitability,
    book-to-market, −asset growth and −share issuance, among ``valid`` stocks
    that have all four."""
    parts = {"gross_profitability": 1.0, "book_to_market": 1.0, "asset_growth": -1.0,
             "share_issuance": -1.0}
    frames = {k: fund[k].reindex(index=valid.index, columns=valid.columns) for k in parts}
    have_all = valid.copy()
    for df in frames.values():
        have_all &= df.notna()
    ranks = [(sign * frames[k]).where(have_all).rank(axis=1, pct=True) for k, sign in parts.items()]
    return (sum(ranks) / len(ranks)).where(have_all)


@register_strategy("quality_value")
class QualityValue(BaseStrategy):
    description = ("Composite of four 10-K anomalies, no ML: average cross-sectional rank of gross "
                   "profitability, book-to-market, low asset growth and low share issuance; long "
                   "the top decile, equal weight, monthly.")
    reference = ("Novy-Marx (2013) 'The Other Side of Value: The Gross Profitability Premium', JFE; "
                 "Fama & French (2015) 'A Five-Factor Asset Pricing Model', JFE; Cooper, Gulen & "
                 "Schill (2008) 'Asset Growth and the Cross-Section of Stock Returns', JF; Pontiff & "
                 "Woodgate (2008) 'Share Issuance and Cross-Sectional Returns', JF")
    default_universe = "sp500_pit"
    requires = ("fundamentals",)
    defaults = {"quantile": 0.1}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"fundamentals": _synthetic_fundamentals(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "fundamentals" not in inputs:
            raise ValueError("quality_value needs inputs['fundamentals'] from "
                             "experiments.provider_fundamentals")
        valid = eligible(panel)
        score = quality_value_score(inputs["fundamentals"], valid)
        return _book(panel, score, {"quantile": self.params["quantile"], "long_short": False,
                                    "freq": "M"}, valid=valid)


MAGIC_EXCLUDED_SECTORS = ("Financials", "Utilities")


def magic_formula_picks(ey: pd.Series, roa: pd.Series, ok: pd.Series, sectors: dict,
                        n: int = 30) -> list[str]:
    """Greenblatt's rank sum on one date: among ``ok`` names outside Financials and
    Utilities with earnings yield > 0 and a ROA, rank earnings yield and ROA
    (1 = best), add the ranks and keep the ``n`` lowest sums (ties: higher yield)."""
    keep = ok & (ey > 0) & roa.notna()
    keep &= pd.Series([sectors.get(c) not in MAGIC_EXCLUDED_SECTORS for c in keep.index], index=keep.index)
    names = keep[keep].index
    if len(names) == 0:
        return []
    e, r = ey[names], roa[names]
    df = pd.DataFrame({"sum": e.rank(ascending=False) + r.rank(ascending=False), "ey": e})
    return list(df.sort_values(["sum", "ey"], ascending=[True, False]).index[:n])


@register_strategy("magic_formula")
class MagicFormula(BaseStrategy):
    description = ("Monthly: outside Financials and Utilities, rank stocks with earnings yield > 0 on "
                   "earnings yield and on ROA, add the ranks, hold the 30 lowest sums, equal weight "
                   "(pre-registered v8, trial 188).")
    reference = ("Greenblatt (2006) 'The Little Book That Beats the Market'; Novy-Marx (2013) 'The Other "
                 "Side of Value: The Gross Profitability Premium', JFE")
    default_universe = "sp500_pit"
    requires = ("fundamentals",)
    defaults = {"n_names": 30}
    grid: dict = {}

    @classmethod
    def example_inputs(cls, panel) -> dict:
        return {"fundamentals": _synthetic_fundamentals(panel)}

    def generate(self, panel, inputs=None) -> StrategySignal:
        if not inputs or "fundamentals" not in inputs:
            raise ValueError("magic_formula needs inputs['fundamentals'] from "
                             "experiments.provider_fundamentals")
        idx, cols = panel.close.index, panel.close.columns
        fund = inputs["fundamentals"]
        ey = fund["earnings_yield"].reindex(index=idx, columns=cols)
        roa = fund["roa"].reindex(index=idx, columns=cols)
        ok = without(eligible(panel))
        mask = rebalance_mask(idx, "M")
        targets = pd.DataFrame(float("nan"), index=idx, columns=cols)
        counts = []
        for t in idx[mask.to_numpy()]:
            picks = magic_formula_picks(ey.loc[t], roa.loc[t], ok.loc[t], panel.sectors,
                                        self.params["n_names"])
            row = pd.Series(0.0, index=cols)
            if picks:
                row[picks] = 1.0 / len(picks)
            targets.loc[t] = row
            counts.append(len(picks))
        return StrategySignal(targets, diagnostics={"avg_names": float(sum(counts) / max(len(counts), 1))})
