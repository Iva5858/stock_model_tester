"""Research harness: run a suite of strategy configs under one honest protocol.

Protocol (fixed before any result is looked at, set in ``configs/alpha/suite.yaml``)
--------------------------------------------------------------------------------
1. **Two periods.** Development (start .. ``dev_end``) and holdout
   (``holdout_start`` .. end). Parameter grids are explored on the
   development period only; the holdout is reported once, never tuned on.
2. **Realistic frictions.** Per-universe one-way costs, short borrow fees,
   leverage financing, T-bill yield on cash and a one-day execution lag
   (see ``strategy/engine.py``). Every config is also re-run across a grid of
   cost levels to find the cost at which its edge disappears.
3. **Multiple-testing correction.** Every config and every grid point tried
   counts as a trial. The Deflated Sharpe Ratio asks whether a config's
   Sharpe beats the best you would expect by luck among that many trials.
4. **Rule-based blend.** The combination portfolio's components are chosen
   by a mechanical rule on development-period statistics only, then
   weighted by inverse volatility; its holdout result is out of sample.
"""
from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from evaluation.alpha_store import AlphaResultsStore
from evaluation.performance import (FF6_FACTORS, deflated_sharpe_ratio, expected_max_sharpe, factor_regression,
                                    performance_summary, probabilistic_sharpe_ratio)
from strategy.combine import risk_parity_blend
from strategy.engine import EngineConfig, run_backtest
from strategy.library import get_strategy

logger = logging.getLogger(__name__)


@dataclass
class SuiteConfig:
    start: str = "2000-01-01"
    end: str | None = None
    dev_end: str = "2017-12-31"
    holdout_start: str = "2018-01-01"
    execution_lag: int = 1
    cost_bps: dict = field(default_factory=lambda: {"sp500": 5.0, "sp500_pit": 5.0,
                                                    "sector_etfs": 2.0, "spy": 2.0})
    borrow_bps: float = 50.0
    financing_spread_bps: float = 100.0
    cost_grid: list = field(default_factory=lambda: [0, 2, 5, 10, 20, 40])
    benchmark: str = "buy_hold"
    configs: list = field(default_factory=list)
    blend: dict = field(default_factory=lambda: {"min_dev_psr": 0.95, "beat_benchmark": True,
                                                 "exclude": ["buy_hold", "equal_weight"]})
    sensitivity: bool = True
    #: earlier suites whose trials count toward this suite's multiple-testing bar
    prior_suites: list = field(default_factory=list)
    #: rename strategies' default universes for this suite, e.g. {sp500_pit: sp500}
    #: pins an older suite to the universe its published results used
    universe_alias: dict = field(default_factory=dict)
    #: the verdict rule: "" = the v4 rule; "scorecard_v11" = scorecard tiers (docs/research/PASS_STANDARD.md)
    pass_standard: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "SuiteConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class ConfigSpec:
    strategy: str
    params: dict
    label: str
    universe: str
    #: pre-registered category deciding the pass criteria (long_only / market_neutral / timing)
    category: str = ""
    #: reference configs (benchmarks re-run for comparison) are not counted as new trials
    reference: bool = False

    @classmethod
    def parse(cls, d: dict, alias: dict | None = None) -> "ConfigSpec":
        strat_cls = get_strategy(d["strategy"])
        params = d.get("params", {}) or {}
        label = d.get("label") or strat_cls(**params).label()
        universe = d.get("universe") or (alias or {}).get(strat_cls.default_universe, strat_cls.default_universe)
        return cls(d["strategy"], params, label, universe,
                   d.get("category", ""), bool(d.get("reference", False)))


def _engine(cfg: SuiteConfig, universe: str, bps: float | None = None) -> EngineConfig:
    return EngineConfig(cost_bps=cfg.cost_bps.get(universe, 5.0) if bps is None else bps,
                        borrow_bps=cfg.borrow_bps, financing_spread_bps=cfg.financing_spread_bps,
                        execution_lag=cfg.execution_lag)


def _active_start(out) -> pd.Timestamp | None:
    """First day the book holds anything: skip the warm-up before it."""
    live = out.gross_exposure[out.gross_exposure > 1e-9]
    return live.index[0] if len(live) else None


def _period(series: pd.Series, start, end) -> pd.Series:
    return series.loc[start:end]


class SuiteRunner:
    def __init__(self, cfg: SuiteConfig, panels: dict, store: AlphaResultsStore,
                 providers: dict[str, Callable] | None = None,
                 factors: pd.DataFrame | None = None):
        self.cfg = cfg
        self.panels = panels
        self.store = store
        self.providers = providers or {}
        self.factors = factors
        self._inputs_cache: dict = {}
        spy_panel = next(p for p in panels.values() if "SPY" in p.close.columns)
        self.spy = spy_panel.returns("cc")["SPY"]
        self.rf = spy_panel.rf_daily

    # ── single config ────────────────────────────────────────────────────────
    def inputs_for(self, strat, universe: str) -> dict:
        inputs = {"execution_lag": self.cfg.execution_lag}
        for req in strat.requires:
            key = (req, universe)
            if key not in self._inputs_cache:
                logger.info("Computing signal provider '%s' on %s", req, universe)
                self._inputs_cache[key] = self.providers[req](self.panels[universe],
                                                              execution_lag=self.cfg.execution_lag)
            scores, diag = self._inputs_cache[key]
            inputs[req] = scores
            inputs[f"{req}__diagnostics"] = diag
        return inputs

    def backtest(self, spec: ConfigSpec, bps: float | None = None, params: dict | None = None):
        strat_cls = get_strategy(spec.strategy)
        panel = self.panels[spec.universe]
        strat = strat_cls(**(params if params is not None else spec.params))
        inputs = self.inputs_for(strat, spec.universe)   # instance: combo knows its own requires
        sig = strat.generate(panel, inputs)
        out = run_backtest(sig.targets, panel.returns(sig.session), panel.rf_daily,
                           _engine(self.cfg, spec.universe, bps), session=sig.session)
        return sig, out, inputs

    def _excess(self, x: pd.Series) -> pd.Series:
        """Returns in excess of the daily risk-free rate (0 where it is missing)."""
        return x - self.rf.reindex(x.index).fillna(0.0)

    def summarize(self, net: pd.Series, out=None) -> dict:
        c = self.cfg
        kw = {}
        if out is not None:
            kw = {"turnover": out.turnover, "gross_exposure": out.gross_exposure}
        res = {}
        for name, (a, b) in {"full": (None, None), "dev": (None, c.dev_end),
                             "holdout": (c.holdout_start, None)}.items():
            r = _period(net, a, b)
            if len(r) < 60:
                res[name] = {}
                continue
            res[name] = performance_summary(r, self.rf, benchmark=self.spy, **kw)
        return res

    # ── suite ────────────────────────────────────────────────────────────────
    def run(self, suite_id: str, progress: Callable[[str], None] = print) -> dict:
        c = self.cfg
        specs = [ConfigSpec.parse(d, c.universe_alias) for d in c.configs]
        results: dict[str, dict] = {}
        nets: dict[str, pd.Series] = {}
        dev_trial_srs: list[float] = []

        for spec in specs:
            progress(f"  backtest  {spec.label:<34} [{spec.universe}]")
            sig, out, inputs = self.backtest(spec)
            start = _active_start(out)
            frame = out.frame().loc[start:]
            net = frame["net"]
            nets[spec.label] = net
            summ = self.summarize(net, out)
            # Cost sensitivity: same signal, different friction.
            cost_curve = {}
            for bps in c.cost_grid:
                o = run_backtest(sig.targets, self.panels[spec.universe].returns(sig.session),
                                 self.panels[spec.universe].rf_daily, _engine(c, spec.universe, bps),
                                 session=sig.session)
                rr = o.returns.loc[start:]
                cost_curve[str(bps)] = {
                    "full": performance_summary(rr, self.rf, bootstrap=False)["sharpe"],
                    "holdout": performance_summary(_period(rr, c.holdout_start, None), self.rf,
                                                   bootstrap=False)["sharpe"],
                }
            attribution = {}
            if self.factors is not None:
                attribution = factor_regression(self._excess(net), self.factors[FF6_FACTORS])
            dev_ex = self._excess(_period(net, None, c.dev_end))
            dev_sr = float(dev_ex.mean() / dev_ex.std(ddof=1)) if len(dev_ex) > 60 else float("nan")
            if not spec.reference:
                dev_trial_srs.append(dev_sr)

            rows_set = sig.targets.dropna(how="all")
            extras = {"last_target": rows_set.iloc[[-1]].T.rename(columns=lambda _: "weight")
                      if len(rows_set) else pd.DataFrame()}
            for k, v in inputs.items():
                if k.endswith("__diagnostics") and isinstance(v, dict):
                    for dk, dv in v.items():
                        if isinstance(dv, (pd.Series, pd.DataFrame)) and len(dv):
                            extras[f"{k.split('__')[0]}_{dk}"] = dv
            diag = {k: v for k, v in sig.diagnostics.items() if not isinstance(v, (pd.Series, pd.DataFrame))}
            for k, v in inputs.items():
                if k.endswith("__diagnostics"):
                    diag.update({dk: dv for dk, dv in v.items() if isinstance(dv, (int, float))})

            strat_cls = get_strategy(spec.strategy)
            results[spec.label] = {
                "strategy": spec.strategy, "universe": spec.universe, "params": spec.params,
                "category": spec.category, "is_reference": spec.reference,
                "description": strat_cls.description, "reference": strat_cls.reference,
                "cost_bps": c.cost_bps.get(spec.universe), "summary": summ,
                "cost_curve": cost_curve, "attribution": attribution, "diagnostics": diag,
            }
            self.store.save_config(suite_id, spec.label, frame, dict(results[spec.label]), extras=extras)

        # ── alpha against the survivorship-bias proxy (pre-registered v4 test) ─
        if "equal_weight" in nets:
            ew = nets["equal_weight"]
            for label, net in nets.items():
                if label == "equal_weight":
                    continue
                vs = {}
                for period, (a, b) in {"dev": (None, c.dev_end), "holdout": (c.holdout_start, None)}.items():
                    r = _period(net, a, b)
                    rf_p = self.rf.reindex(r.index).fillna(0.0)
                    ew_ex = (ew.reindex(r.index) - rf_p).rename("ew")
                    reg = factor_regression(r - rf_p, ew_ex.to_frame()) if len(r) > 60 else {}
                    vs[period] = {"alpha_ann": reg.get("alpha_ann"), "alpha_t": reg.get("alpha_t"),
                                  "beta": reg.get("beta_ew")}
                results[label]["vs_equal_weight"] = vs

        # ── sensitivity grids (development period only) ──────────────────────
        sensitivity: dict[str, list] = {}
        if c.sensitivity:
            seen = set()
            for spec in specs:
                strat_cls = get_strategy(spec.strategy)
                if not strat_cls.grid or spec.strategy in seen:
                    continue
                seen.add(spec.strategy)
                keys = list(strat_cls.grid)
                rows = []
                for combo in itertools.product(*(strat_cls.grid[k] for k in keys)):
                    params = {**spec.params, **dict(zip(keys, combo))}
                    try:
                        _, out, _ = self.backtest(spec, params=params)
                    except Exception as exc:  # a grid point may be degenerate
                        logger.warning("grid point %s %s failed: %s", spec.strategy, params, exc)
                        continue
                    r = _period(out.returns.loc[_active_start(out):], None, c.dev_end)
                    ex = self._excess(r)
                    sr = float(ex.mean() / ex.std(ddof=1)) if len(ex) > 60 and ex.std() > 0 else float("nan")
                    dev_trial_srs.append(sr)
                    rows.append({**dict(zip(keys, combo)), "dev_sharpe": sr * math.sqrt(252)})
                sensitivity[spec.strategy] = rows
                progress(f"  grid      {spec.strategy:<34} {len(rows)} points")

        # ── multiple-testing correction ──────────────────────────────────────
        # Trials from earlier suites still count: the same researcher searched them.
        own_srs = [x for x in dev_trial_srs if np.isfinite(x)]
        n_own = len(own_srs)
        for prior in c.prior_suites:
            prior_srs = self.store.load_suite(prior).get("dev_trial_sharpes_ann", [])
            dev_trial_srs.extend(x / math.sqrt(252) for x in prior_srs)
        n_trials = len([s for s in dev_trial_srs if np.isfinite(s)])
        hold_srs = []
        for label, net in nets.items():
            h = _period(net, c.holdout_start, None)
            ex = self._excess(h)
            hold_srs.append(float(ex.mean() / ex.std(ddof=1)) if len(ex) > 60 else float("nan"))
        for label, net in nets.items():
            d = _period(net, None, c.dev_end)
            h = _period(net, c.holdout_start, None)
            results[label]["dsr_dev"] = (deflated_sharpe_ratio(self._excess(d), dev_trial_srs, n_trials)
                                         if len(d) > 60 else None)
            results[label]["dsr_holdout"] = (deflated_sharpe_ratio(self._excess(h), hold_srs, len(hold_srs))
                                             if len(h) > 60 else None)

        # ── rule-based blend ─────────────────────────────────────────────────
        bench_dev = results.get(c.benchmark, {}).get("summary", {}).get("dev", {}).get("sharpe", -np.inf)
        chosen = []
        for label, res in (results.items() if c.blend else []):
            dev = res["summary"].get("dev", {})
            if res["strategy"] in c.blend.get("exclude", []) or not dev:
                continue
            if dev.get("psr_0", 0) < c.blend.get("min_dev_psr", 0.95):
                continue
            if c.blend.get("beat_benchmark", True) and dev.get("sharpe", -np.inf) <= bench_dev:
                continue
            chosen.append(label)
        blend_result = None
        if len(chosen) >= 2:
            blended, weights = risk_parity_blend({k: nets[k] for k in chosen}, rf=self.rf)
            frame = pd.DataFrame({"net": blended})
            summ = self.summarize(blended)
            d = _period(blended, None, c.dev_end)
            h = _period(blended, c.holdout_start, None)
            blend_result = {
                "strategy": "blend", "universe": "mixed", "params": {"components": chosen},
                "description": "Inverse-volatility blend of configs selected by the development-period rule.",
                "reference": "Forecast/strategy combination: Timmermann (2006); rpaper_1 (Turgay 2025)",
                "summary": summ, "cost_curve": {}, "diagnostics": {
                    "avg_weights": weights.mean().round(3).to_dict()},
                "attribution": factor_regression(self._excess(blended), self.factors[FF6_FACTORS])
                if self.factors is not None else {},
                "dsr_dev": deflated_sharpe_ratio(self._excess(d), dev_trial_srs, n_trials),
                "dsr_holdout": probabilistic_sharpe_ratio(self._excess(h)),
            }
            results["blend"] = blend_result
            self.store.save_config(suite_id, "blend", frame, blend_result, extras={"weights": weights})

        finite = np.array([x for x in dev_trial_srs if np.isfinite(x)])
        luck_bar = (expected_max_sharpe(len(finite), float(np.var(finite, ddof=1))) * math.sqrt(252)
                    if len(finite) > 1 else float("nan"))
        summary = {
            "expected_max_sharpe_by_luck_ann": luck_bar,
            # only this suite's own trials, so chained suites never double count
            "dev_trial_sharpes_ann": [float(x * math.sqrt(252)) for x in own_srs],
            "protocol": {k: getattr(c, k) for k in ("start", "end", "dev_end", "holdout_start",
                                                    "execution_lag", "cost_bps", "borrow_bps",
                                                    "financing_spread_bps", "cost_grid", "benchmark", "blend")}
            | ({"pass_standard": c.pass_standard} if c.pass_standard else {}),
            "n_trials_dev": n_trials,
            "n_trials_this_suite": n_own,
            "results": results,
            "sensitivity": sensitivity,
            "blend_components": chosen,
        }
        self.store.save_suite(suite_id, summary)
        return summary
