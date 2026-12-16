"""Build the strategy-suite report (markdown tables + PNG figures).

Reads only through ``AlphaResultsStore``. The narrative conclusions live in
``docs/research/FINDINGS.md`` (written by a person); this file regenerates
the numbers behind them so they can be re-checked after every run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .alpha_store import AlphaResultsStore
from .performance import FF6_FACTORS


def _f(v, fmt="{:.2f}", na="–"):
    if v is None:
        return na
    try:
        if not np.isfinite(v):
            return na
    except TypeError:
        return str(v)
    return fmt.format(v)


def breakeven_bps(curve: dict) -> float:
    """One-way cost at which the full-period Sharpe crosses zero (linear interp)."""
    pts = sorted((float(k), v["full"]) for k, v in curve.items() if v.get("full") is not None)
    if not pts:
        return float("nan")
    if pts[0][1] <= 0:
        return 0.0
    for (b0, s0), (b1, s1) in zip(pts, pts[1:]):
        if s0 > 0 >= s1:
            return b0 + (b1 - b0) * s0 / (s0 - s1)
    return float("inf")


def verdict(v: dict, bench_hold: dict) -> tuple[str, str]:
    """Apply the pre-registered pass criteria (PREREGISTRATION_v4.md)."""
    h = v["summary"].get("holdout", {})
    cat = v.get("category")
    sr, b_sr = h.get("sharpe"), bench_hold.get("sharpe")
    if sr is None:
        return "no data", ""
    if cat == "long_only":
        a = (v.get("vs_equal_weight") or {}).get("holdout", {})
        t = a.get("alpha_t")
        ok = (t is not None and t >= 2.0) and sr > b_sr
        why = f"alpha vs equal-weight t = {_f(t, '{:.1f}')} (need ≥ 2.0); Sharpe {sr:.2f} vs SPY {b_sr:.2f}"
    elif cat == "market_neutral":
        psr = h.get("psr_0")
        ok = sr >= 0.5 and (psr or 0) >= 0.95
        why = f"Sharpe {sr:.2f} (need ≥ 0.50); PSR {_f(psr)} (need ≥ 0.95)"
    elif cat == "timing":
        mdd, b_mdd = h.get("max_drawdown"), bench_hold.get("max_drawdown")
        ok = sr > b_sr and mdd >= b_mdd
        why = f"Sharpe {sr:.2f} vs SPY {b_sr:.2f}; max DD {mdd:.0%} vs SPY {b_mdd:.0%}"
    else:
        return "reference", ""
    if not ok:
        return "FAIL", why
    dsr = v.get("dsr_dev")
    return ("PASS — established" if (dsr or 0) >= 0.5 else "PASS — promising, not established"), \
        why + f"; DSR(dev) {_f(dsr)}"


def preregistered_verdicts(res: dict, bench: str) -> list[str]:
    bh = res[bench]["summary"]["holdout"]
    L = ["## Pre-registered verdicts\n",
         "Criteria fixed in [PREREGISTRATION_v4.md](PREREGISTRATION_v4.md) before any v4 result was seen.\n",
         "| Strategy | Category | Verdict | Holdout evidence |", "|---|---|---|---|"]
    for k, v in res.items():
        if not v.get("category"):
            continue
        verdict_s, why = verdict(v, bh)
        L.append(f"| {k} | {v['category']} | **{verdict_s}** | {why} |")
    L.append("")
    return L


def yearly_vs_benchmark(nets: dict[str, pd.Series], bench: str) -> pd.DataFrame:
    """Calendar-year compounded net return of each strategy minus the
    benchmark's (rows: strategies, columns: years). A year counts only when
    the strategy has returns in it; the first and last years may be partial."""
    b = nets[bench]
    by = (1 + b).groupby(b.index.year).prod() - 1
    rows = {}
    for k, r in nets.items():
        if k == bench:
            continue
        r = r.dropna()
        active = r.ne(0).groupby(r.index.year).any()
        yr = ((1 + r).groupby(r.index.year).prod() - 1)[active]
        rows[k] = yr - by.reindex(yr.index)
    return pd.DataFrame(rows).T.sort_index(axis=1)


COVID_CRASH = ("2020-02-19", "2020-04-30")   # SPY peak to the end of the rebound month


def sharpe_ann(r: pd.Series, rf: pd.Series | None = None) -> float:
    """Annualised Sharpe of daily returns, on excess over ``rf`` when given."""
    r = r.dropna()
    if rf is not None:
        r = r - rf.reindex(r.index).fillna(0.0)
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(252)) if len(r) > 20 and sd > 0 else float("nan")


def recent_and_ex_crash(nets: dict[str, pd.Series], bench: str, holdout_start: str,
                        rf: pd.Series | None = None, years: int = 3,
                        crash: tuple[str, str] = COVID_CRASH) -> pd.DataFrame:
    """Per strategy: holdout Sharpe, holdout Sharpe without the ``crash``
    window, and the Sharpe over the last ``years`` years (benchmark included
    as a row). All on the same returns basis, so the columns compare."""
    end = max(r.dropna().index[-1] for r in nets.values())
    recent_start = end - pd.DateOffset(years=years)
    out = {}
    for k, r in nets.items():
        h = r.loc[holdout_start:]
        ex = h[(h.index < crash[0]) | (h.index > crash[1])]
        out[k] = {"holdout": sharpe_ann(h, rf), "holdout_ex_crash": sharpe_ann(ex, rf),
                  f"last_{years}y": sharpe_ann(r.loc[recent_start:], rf)}
    return pd.DataFrame(out).T


SCORECARD_CHECKS = {
    "holdout_rule": "Passes its pre-registered holdout rule",
    "dev": "Beat SPY's Sharpe in development (same dates)",
    "consistent": "Rolling 3-year Sharpe ≥ SPY's in ≥ 60% of windows",
    "not_one_year": "Holdout still ≥ SPY without its best year",
    "recent": "Last 3 years: Sharpe ≥ SPY's",
    "ex_crash": "Holdout without the COVID crash: Sharpe ≥ SPY's",
    "costs": "Break-even cost ≥ 3× the assumed cost",
    "factors": "Full-period Fama-French-6 alpha t ≥ 2",
    "luck": "Development Deflated Sharpe ≥ 0.95",
}

#: The binding pass standard from suite v11 (docs/research/PASS_STANDARD.md).
PASS_STANDARD = "scorecard_v11"
WINNER_REQUIRED = ("holdout_rule", "dev", "consistent", "not_one_year", "recent", "ex_crash", "costs")
PROMISING_REQUIRED = ("holdout_rule", "costs")
TIERS = {
    "WINNER": "checks 1–7 all pass and at least one of factors / luck (≥ 8/9)",
    "PROMISING": "holdout rule and costs pass, ≥ 7/9 in total",
    "FAIL": "anything else",
}


def scorecard_tier(row) -> str:
    """Tier of one scorecard row under the v11 standard. A check that could
    not be computed (NaN) counts as failed."""
    ok = {c: row.get(c) is True or row.get(c) == 1.0 for c in SCORECARD_CHECKS}
    n = sum(ok.values())
    if all(ok[c] for c in WINNER_REQUIRED) and (ok["factors"] or ok["luck"]):
        return "WINNER"
    if all(ok[c] for c in PROMISING_REQUIRED) and n >= 7:
        return "PROMISING"
    return "FAIL"


def _active(r: pd.Series) -> pd.Series:
    r = r.dropna()
    nz = r.ne(0)
    return r.loc[nz.idxmax():] if nz.any() else r.iloc[0:0]


def rolling_win_share(r: pd.Series, b: pd.Series, rf: pd.Series | None = None, window: int = 756,
                      step: int = 21) -> float:
    """Share of rolling ``window``-session windows (every ``step`` sessions)
    in which the strategy's Sharpe is at least the benchmark's."""
    r = _active(r)
    if rf is not None:
        r, b = r - rf.reindex(r.index).fillna(0.0), b - rf.reindex(b.index).fillna(0.0)
    b = b.reindex(r.index)
    wins = n = 0
    for end in range(window, len(r) + 1, step):
        x, y = r.iloc[end - window:end], b.iloc[end - window:end]
        if x.std() > 0 and y.std() > 0:
            n += 1
            wins += x.mean() / x.std() >= y.mean() / y.std()
    return wins / n if n else float("nan")


def robustness_scorecard(res: dict, nets: dict[str, pd.Series], bench: str, holdout_start: str,
                         dev_end: str, rf: pd.Series | None = None) -> pd.DataFrame:
    """Nine pass/fail checks per strategy (see ``SCORECARD_CHECKS``), each a
    different way a backtest can mislead: one window, one year, one crash,
    decay, costs, factor exposure, luck. Descriptive: it never changes a
    pre-registered verdict. NaN = not computable."""
    b = nets[bench]
    bh = res[bench]["summary"]["holdout"]
    rc = recent_and_ex_crash(nets, bench, holdout_start, rf)
    rows = {}
    for k, v in res.items():
        if k == bench or v.get("is_reference") or k not in nets:
            continue
        r = nets[k]
        act = _active(r)
        dev = act.loc[:dev_end]
        hold = r.loc[holdout_start:]
        bhold = b.loc[holdout_start:]
        yv = ((1 + hold).groupby(hold.index.year).prod() - (1 + bhold).groupby(bhold.index.year).prod())
        best = yv.idxmax() if len(yv) else None
        keep = hold.index.year != best
        be = breakeven_bps(v["cost_curve"]) if v.get("cost_curve") else float("nan")
        cost = v.get("cost_bps") or 0.0
        att = v.get("attribution") or {}
        checks = {
            "holdout_rule": verdict(v, bh)[0].startswith("PASS"),
            "dev": sharpe_ann(dev, rf) >= sharpe_ann(b.reindex(dev.index), rf) if len(dev) > 252 else np.nan,
            "consistent": rolling_win_share(r, b, rf) >= 0.6,
            "not_one_year": (sharpe_ann(hold[keep], rf) >= sharpe_ann(bhold[keep], rf)) if best else np.nan,
            "recent": rc.loc[k, "last_3y"] >= rc.loc[bench, "last_3y"],
            "ex_crash": rc.loc[k, "holdout_ex_crash"] >= rc.loc[bench, "holdout_ex_crash"],
            "costs": bool(np.isnan(be) or be >= 3 * cost) if v.get("cost_curve") else np.nan,
            "factors": (att.get("alpha_t") or -9) >= 2.0,
            "luck": (v.get("dsr_dev") or 0) >= 0.95,
        }
        rows[k] = {c: (np.nan if (isinstance(x, float) and np.isnan(x)) else bool(x)) for c, x in checks.items()}
    out = pd.DataFrame(rows).T
    if not out.empty:
        out["score"] = out[list(SCORECARD_CHECKS)].apply(lambda s: int(np.nansum(s.astype(float))), axis=1)
        out["tier"] = [scorecard_tier(out.loc[k]) for k in out.index]
    return out


def scorecard_lines(sc: pd.DataFrame, res: dict) -> list[str]:
    """Markdown table for a scorecard (✓ pass, ✗ fail, – not computable)."""
    cols = list(SCORECARD_CHECKS)
    L = ["| Strategy | Category | " + " | ".join(f"{i + 1}" for i in range(len(cols))) + " | Score | Tier |",
         "|---|---|" + ":-:|" * len(cols) + "---:|---|"]
    mark = {True: "✓", False: "✗"}
    for k in sc.sort_values("score", ascending=False).index:
        L.append(f"| {k} | {res[k].get('category') or ''} | "
                 + " | ".join(mark.get(sc.loc[k, c], "–") for c in cols) + f" | {sc.loc[k, 'score']}/{len(cols)} | {sc.loc[k, 'tier']} |")
    L.append("")
    L.append("Checks: " + "; ".join(f"**{i + 1}** {SCORECARD_CHECKS[c]}" for i, c in enumerate(cols)) + ".")
    L.append("")
    L.append("Tiers ([PASS_STANDARD.md](PASS_STANDARD.md), binding from v11): "
             + "; ".join(f"**{t}** {d}" for t, d in TIERS.items()) + ". A check that cannot be computed counts as failed.")
    return L


GFC_CRASH = ("2007-10-09", "2009-03-09")   # SPY peak to trough
DEV_CHECKS = {
    "D1": "Dev Sharpe ≥ SPY's",
    "D2": "Rolling 3-year Sharpe ≥ SPY's in ≥ 60% of dev windows",
    "D3": "Dev Sharpe ≥ SPY's without its best dev year",
    "D4": "Last 3 dev years (2015–2017): Sharpe ≥ SPY's",
    "D5": "Dev without the 2008 crash: Sharpe ≥ SPY's",
    "D6": "Dev Deflated Sharpe ≥ 0.95",
}


def dev_scorecard(res: dict, nets: dict[str, pd.Series], bench: str, holdout_start: str, dev_end: str,
                  rf: pd.Series | None = None) -> pd.DataFrame:
    """Checks D1–D6 on development data only (PASS_STANDARD.md, retest part 3),
    plus ``dev_gap`` (dev Sharpe minus SPY's) and ``outcome`` (holdout Sharpe
    minus SPY's), so a selection rule can be judged on data it never saw.
    A check that cannot be computed counts as failed."""
    b = nets[bench]
    rows = {}
    for k, v in res.items():
        if k == bench or v.get("is_reference") or k not in nets:
            continue
        r = nets[k]
        dev = _active(r).loc[:dev_end]
        if len(dev) < 252:
            continue
        bdev = b.reindex(dev.index)
        yv = (1 + dev).groupby(dev.index.year).prod() - (1 + bdev).groupby(bdev.index.year).prod()
        keep = dev.index.year != yv.idxmax()
        last = dev.index >= pd.Timestamp(dev_end) - pd.DateOffset(years=3)
        ex = (dev.index < GFC_CRASH[0]) | (dev.index > GFC_CRASH[1])
        win = rolling_win_share(dev, bdev, rf) if len(dev) > 756 else float("nan")

        def ge(m):
            return sharpe_ann(dev[m], rf) >= sharpe_ann(bdev[m], rf) if m.sum() > 60 else False
        allm = np.ones(len(dev), bool)
        hold, bhold = r.loc[holdout_start:], b.loc[holdout_start:]
        rows[k] = {"D1": ge(allm), "D2": bool(win >= 0.6), "D3": ge(keep), "D4": ge(last), "D5": ge(ex),
                   "D6": (v.get("dsr_dev") or 0) >= 0.95,
                   "dev_gap": sharpe_ann(dev, rf) - sharpe_ann(bdev, rf),
                   "outcome": sharpe_ann(hold, rf) - sharpe_ann(bhold, rf)}
    out = pd.DataFrame(rows).T
    if not out.empty:
        out[list(DEV_CHECKS)] = out[list(DEV_CHECKS)].astype(bool)
        out["dev_score"] = out[list(DEV_CHECKS)].sum(axis=1).astype(int)
        out[["dev_gap", "outcome"]] = out[["dev_gap", "outcome"]].astype(float)
    return out


def selection_test_lines(ds: pd.DataFrame) -> list[str]:
    """Does a dev-only scorecard pick holdout winners better than dev Sharpe
    alone? (PASS_STANDARD.md, retest part 3.)"""
    ds = ds.dropna(subset=["outcome"])
    rules = {"naive (D1 only: dev Sharpe ≥ SPY's)": ds["D1"],
             "dev scorecard (≥ 5 of D1–D6)": ds["dev_score"] >= 5}
    L = ["## Does the scorecard pick better than one number?\n",
         f"_{len(ds)} strategies. Selection uses development data only (to 2017); the outcome is holdout "
         "Sharpe minus SPY's. A hit is an outcome ≥ 0. Pre-registered in [PASS_STANDARD.md](PASS_STANDARD.md)._\n",
         "| Rule | Selected | Hit rate (selected) | Mean outcome (selected) | Rejected | Hit rate (rejected) "
         "| Mean outcome (rejected) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, sel in rules.items():
        a, r = ds.loc[sel, "outcome"], ds.loc[~sel, "outcome"]
        L.append(f"| {name} | {len(a)} | {_f((a >= 0).mean(), '{:.0%}')} | {_f(a.mean(), '{:+.2f}')} | "
                 f"{len(r)} | {_f((r >= 0).mean(), '{:.0%}')} | {_f(r.mean(), '{:+.2f}')} |")
    rho_score = ds["dev_score"].corr(ds["outcome"], method="spearman")
    rho_gap = ds["dev_gap"].corr(ds["outcome"], method="spearman")
    L += ["", f"Spearman rank correlation with the outcome: dev score (0–6) {_f(rho_score)}; "
          f"dev Sharpe gap alone {_f(rho_gap)}.", ""]
    hit = {n: (ds.loc[s, "outcome"] >= 0).mean() for n, s in rules.items()}
    h_naive, h_card = hit.values()
    better = (h_card > h_naive) and (rho_score > rho_gap)
    L.append("**Reading (pre-registered):** the scorecard picks better if its selected hit rate is above "
             "naive's and its rank correlation is above the dev Sharpe gap's. Result: "
             + ("**yes, on both**." if better else "**no**" + (
                 " (hit rate higher, correlation not)." if h_card > h_naive else
                 " (correlation higher, hit rate not)." if rho_score > rho_gap else " (neither).")))
    L.append("")
    L.append("Dev checks: " + "; ".join(f"**{c}** {d}" for c, d in DEV_CHECKS.items()) + ".")
    L.append("")
    return L


def build_scorecard(store: AlphaResultsStore, suite_ids: list[str], out_path: Path,
                    rf: pd.Series | None = None) -> Path:
    """One robustness scorecard across several suites: every non-reference
    config of each suite, judged by the same nine checks. Writes markdown."""
    frames, meta, dev_frames, seen = [], {}, [], set()
    for sid in suite_ids:
        suite = store.load_suite(sid)
        res, proto = suite["results"], suite["protocol"]
        bench = proto["benchmark"]
        nets = {}
        for label in res:
            try:
                nets[label] = store.load_returns(sid, label)["net"]
            except FileNotFoundError:
                pass
        if bench not in nets:
            continue
        sc = robustness_scorecard(res, nets, bench, proto["holdout_start"], proto["dev_end"], rf)
        if sc.empty:
            continue
        tag = sid.replace('suite_', '').replace('_main', '')
        sc.index = [f"{k} [{tag}]" for k in sc.index]
        frames.append(sc)
        ds = dev_scorecard(res, nets, bench, proto["holdout_start"], proto["dev_end"], rf)
        ds = ds.loc[[k for k in ds.index if k not in seen]]   # duplicate labels: the earliest suite's run
        seen.update(ds.index)
        dev_frames.append(ds)
        for k in res:
            meta[f"{k} [{sid.replace('suite_', '').replace('_main', '')}]"] = res[k]
    allsc = pd.concat(frames) if frames else pd.DataFrame()
    L = ["# Robustness scorecard: every backtested strategy\n",
         "_Auto-generated by `python run.py alpha scorecard`. Each strategy as run in its suite (in brackets), "
         "judged by the same nine checks. Check 1 is the pre-registered verdict; the rest are descriptive. "
         "Sharpe ratios are on excess returns over T-bills._\n"]
    if not allsc.empty:
        dist = allsc["score"].value_counts().sort_index(ascending=False)
        L.append("Score distribution: " + ", ".join(f"{s}/9: {n}" for s, n in dist.items()) + ".\n")
        tiers = allsc["tier"].value_counts()
        L.append("Tiers under the v11 standard: " + ", ".join(f"{t}: {int(tiers.get(t, 0))}" for t in TIERS)
                 + ". For suites before v11 this is description only; their verdicts stay under the rule they "
                 "were pre-registered with, and every holdout year has been seen, so a strategy that reaches a "
                 "tier here is a candidate for a forward paper test, not a confirmed winner.\n")
        L.extend(scorecard_lines(allsc, meta))
        L.append("")
    dev_all = pd.concat(dev_frames) if dev_frames else pd.DataFrame()
    if not dev_all.empty:
        L.extend(selection_test_lines(dev_all))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(L) + "\n")
    return out_path


def build_report(store: AlphaResultsStore, out_dir: Path, suite_id: str | None = None,
                 highlight: list[str] | None = None, tag: str = "", rf: pd.Series | None = None) -> Path:
    """Write ``RESULTS{tag}.md`` and ``figures{tag}/`` (tag e.g. "_v4")."""
    suite = store.load_suite(suite_id)
    sid = suite["suite_id"]
    res = suite["results"]
    proto = suite["protocol"]
    bench = proto["benchmark"]
    fig_dir = out_dir / f"figures{tag}"
    fig_dir.mkdir(parents=True, exist_ok=True)

    nets = {}
    for label in res:
        try:
            nets[label] = store.load_returns(sid, label)["net"]
        except FileNotFoundError:
            pass

    # ── figures ────────────────────────────────────────────────────────────
    highlight = [h for h in (highlight or []) if h in nets]
    if not highlight:
        ranked = sorted((k for k in res if k != bench),
                        key=lambda k: res[k]["summary"].get("full", {}).get("sharpe") or -9, reverse=True)
        highlight = ranked[:4]
    curves = {k: nets[k] for k in highlight}
    curves["SPY buy & hold"] = nets[bench]
    plots.equity_curves(curves, proto["holdout_start"], fig_dir / "equity_curves.png")
    plots.drawdowns(curves, fig_dir / "drawdowns.png")

    dvh = pd.DataFrame({k: {"dev_sharpe": v["summary"].get("dev", {}).get("sharpe"),
                            "holdout_sharpe": v["summary"].get("holdout", {}).get("sharpe")}
                        for k, v in res.items()}).T.astype(float)
    plots.dev_vs_holdout(dvh, bench, fig_dir / "dev_vs_holdout.png")

    for period in ("holdout", "full"):
        ci = pd.DataFrame({k: {"sharpe": v["summary"].get(period, {}).get("sharpe"),
                               "lo": v["summary"].get(period, {}).get("sharpe_ci95_lo"),
                               "hi": v["summary"].get(period, {}).get("sharpe_ci95_hi")}
                           for k, v in res.items()}).T.astype(float)
        plots.sharpe_intervals(ci, res[bench]["summary"][period]["sharpe"],
                               fig_dir / f"sharpe_ci_{period}.png",
                               "holdout period" if period == "holdout" else "full period")

    be = pd.Series({k: breakeven_bps(v["cost_curve"]) for k, v in res.items() if v.get("cost_curve")
                    and k != bench})
    assumed = pd.Series({k: res[k].get("cost_bps") for k in be.index}, dtype=float)
    plots.breakeven_costs(be, fig_dir / "breakeven_costs.png", assumed)

    ic_label = next((k for k, v in res.items() if v["strategy"] == "ml_ranker"), None)
    if ic_label:
        ic = store.load_extra(sid, ic_label, "ml_scores_monthly_rank_ic")
        if ic is not None and len(ic):
            plots.monthly_ic(ic.iloc[:, 0], fig_dir / "ml_monthly_ic.png")

    plots.rolling_sharpe({k: v for k, v in nets.items() if k != bench}, nets[bench],
                         fig_dir / "rolling_sharpe_3y.png", holdout_start=proto["holdout_start"])

    hold = pd.DataFrame({k: v.loc[proto["holdout_start"]:] for k, v in nets.items()})
    plots.correlation_heatmap(hold, fig_dir / "correlations_holdout.png",
                              "Correlation of daily returns, holdout period")

    # ── markdown ───────────────────────────────────────────────────────────
    L = []
    L.append(f"# Strategy suite results — `{sid}`\n")
    L.append("_Auto-generated by `python run.py alpha report`. Numbers only; interpretation is in "
             "[FINDINGS.md](FINDINGS.md)._\n")
    L.append("## Protocol\n")
    L.append(f"- Development period: start → **{proto['dev_end']}**; holdout: **{proto['holdout_start']}** → end "
             "(never used for any choice).")
    L.append(f"- Execution lag: **{proto['execution_lag']} day** (signal at close *t*, trade at close *t+1*).")
    L.append(f"- One-way costs (bps): {proto['cost_bps']}; short borrow {proto['borrow_bps']} bps/yr; leverage "
             f"financed at T-bill + {proto['financing_spread_bps']} bps; cash earns the 13-week T-bill.")
    L.append(f"- Trials counted for the Deflated Sharpe Ratio: **{suite['n_trials_dev']}** "
             "(every config + every sensitivity-grid point); best development Sharpe expected from luck "
             f"alone: **{_f(suite.get('expected_max_sharpe_by_luck_ann'))}**.")
    L.append(f"- Blend rule: {proto['blend']} → components: **{', '.join(suite['blend_components']) or 'none'}**.\n")

    def table(period: str) -> list[str]:
        rows = ["| Strategy | Universe | CAGR | Vol | Sharpe [95% CI] | Max DD | Beta | Alpha (t) | Turnover/yr | PSR>0 |",
                "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        order = sorted(res, key=lambda k: res[k]["summary"].get(period, {}).get("sharpe") or -9, reverse=True)
        for k in order:
            s = dict(res[k]["summary"].get(period, {}))
            if not s:
                continue
            if k == bench:  # alpha of the benchmark against itself is not meaningful
                s["alpha_ann"] = s["alpha_t"] = None
            rows.append(
                f"| {'**' + k + '**' if k == bench else k} | {res[k]['universe']} | {_f(s.get('cagr'), '{:.1%}')} | "
                f"{_f(s.get('ann_vol'), '{:.1%}')} | {_f(s.get('sharpe'))} [{_f(s.get('sharpe_ci95_lo'))}, "
                f"{_f(s.get('sharpe_ci95_hi'))}] | {_f(s.get('max_drawdown'), '{:.0%}')} | {_f(s.get('beta'))} | "
                f"{_f(s.get('alpha_ann'), '{:.1%}')} ({_f(s.get('alpha_t'), '{:.1f}')}) | "
                f"{_f(s.get('annual_turnover'), '{:.1f}x')} | {_f(s.get('psr_0'))} |")
        return rows

    for period, title in (("holdout", "Holdout period (out of sample)"), ("dev", "Development period"),
                          ("full", "Full period")):
        L.append(f"## {title}\n")
        span = res[bench]["summary"][period]
        L.append(f"_{span['start']} → {span['end']}. Sharpe is on excess returns over T-bills; alpha and beta "
                 "are vs SPY with Newey-West t-stats; turnover is one-way._\n")
        L += table(period)
        L.append("")

    binding = proto.get("pass_standard") == PASS_STANDARD
    if any(v.get("category") for v in res.values()) and not binding:
        L += preregistered_verdicts(res, bench)

    L.append("## Multiple testing\n")
    L.append("Deflated Sharpe Ratio = probability that the true Sharpe exceeds the best Sharpe expected from "
             "pure luck across all trials (Bailey & López de Prado 2014). > 0.95 is the usual bar.\n")
    L.append("| Strategy | Dev Sharpe | DSR (dev) | Holdout Sharpe | DSR (holdout) |")
    L.append("|---|---:|---:|---:|---:|")
    for k in sorted(res, key=lambda k: res[k].get("dsr_dev") or 0, reverse=True):
        v = res[k]
        L.append(f"| {k} | {_f(v['summary'].get('dev', {}).get('sharpe'))} | {_f(v.get('dsr_dev'))} | "
                 f"{_f(v['summary'].get('holdout', {}).get('sharpe'))} | {_f(v.get('dsr_holdout'))} |")
    L.append("")

    L.append("## Factor attribution (full period)\n")
    L.append("Daily excess returns regressed on Fama-French 5 factors + momentum, Newey-West t-stats. Alpha that "
             "survives here is not explained by known factor exposures.\n")
    L.append("| Strategy | Alpha/yr (t) | Mkt | SMB | HML | RMW | CMA | Mom | R² |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in res.items():
        a = v.get("attribution") or {}
        if not a:
            continue
        L.append(f"| {k} | {_f(a.get('alpha_ann'), '{:.1%}')} ({_f(a.get('alpha_t'), '{:.1f}')}) | "
                 + " | ".join(_f(a.get(f'beta_{c}')) for c in FF6_FACTORS)
                 + f" | {_f(a.get('r2'))} |")
    L.append("")

    L.append("## Cost sensitivity\n")
    grid = proto["cost_grid"]
    L.append("Full-period Sharpe as the one-way cost per trade rises (bps). Break-even = cost where Sharpe hits 0.\n")
    L.append("| Strategy | " + " | ".join(f"{b} bps" for b in grid) + " | Break-even |")
    L.append("|---|" + "---:|" * (len(grid) + 1))
    for k in be.sort_values(ascending=False).index:
        cc = res[k]["cost_curve"]
        L.append(f"| {k} | " + " | ".join(_f(cc[str(b)]["full"]) for b in grid) + f" | {_f(be[k], '{:.0f}')} |")
    L.append("")

    yv = yearly_vs_benchmark(nets, bench) if bench in nets else pd.DataFrame()
    if not yv.empty:
        hy = int(pd.Timestamp(proto["holdout_start"]).year)
        hold_cols = [c for c in yv.columns if c >= hy]
        L.append("## Year by year vs SPY\n")
        L.append("Calendar-year net return minus SPY's, in percentage points (holdout years shown). "
                 "\"Beat\" counts the years with a positive difference. A result carried by one or two "
                 "years is fragile even when its holdout Sharpe looks good.\n")
        L.append("| Strategy | " + " | ".join(str(c) for c in hold_cols)
                 + " | Beat (dev) | Beat (holdout) |")
        L.append("|---|" + "---:|" * (len(hold_cols) + 2))
        for k in yv.index:
            row = yv.loc[k]
            dev, ho = row[[c for c in yv.columns if c < hy]].dropna(), row[hold_cols].dropna()
            L.append(f"| {k} | " + " | ".join(_f(row[c] * 100, "{:+.0f}") for c in hold_cols)
                     + f" | {(dev > 0).sum()}/{len(dev)} | {(ho > 0).sum()}/{len(ho)} |")
        L.append("")

    rc = recent_and_ex_crash(nets, bench, proto["holdout_start"], rf) if bench in nets else pd.DataFrame()
    if not rc.empty:
        basis = "excess returns over T-bills" if rf is not None else "total returns (no T-bill series given)"
        L.append("## Recent performance and the COVID crash\n")
        L.append(f"Sharpe on {basis}. *Ex-COVID* drops {COVID_CRASH[0]} → {COVID_CRASH[1]} from the holdout "
                 "(for the strategy and SPY alike); *last 3 years* shows whether an edge is still there. "
                 "Descriptive only: verdicts use the full holdout. See also "
                 f"[the rolling 3-year chart](figures{tag}/rolling_sharpe_3y.png).\n")
        L.append("| Strategy | Holdout | Holdout ex-COVID | Last 3 years | Last 3 years − SPY |")
        L.append("|---|---:|---:|---:|---:|")
        spy3 = rc.loc[bench, "last_3y"]
        for k in rc.sort_values("last_3y", ascending=False).index:
            row = rc.loc[k]
            name = f"**{k}**" if k == bench else k
            diff = "–" if k == bench else _f(row["last_3y"] - spy3, "{:+.2f}")
            L.append(f"| {name} | {_f(row['holdout'])} | {_f(row['holdout_ex_crash'])} | "
                     f"{_f(row['last_3y'])} | {diff} |")
        L.append("")

    sc = robustness_scorecard(res, nets, bench, proto["holdout_start"], proto["dev_end"], rf) \
        if bench in nets else pd.DataFrame()
    if binding and not sc.empty:
        L.append("## Pre-registered verdicts (v11 standard)\n")
        L.append("Under [PASS_STANDARD.md](PASS_STANDARD.md) the scorecard tier is the verdict.\n")
        L += ["| Strategy | Category | Verdict | Score |", "|---|---|---|---:|"]
        for k in sc.sort_values("score", ascending=False).index:
            L.append(f"| {k} | {res[k].get('category') or ''} | **{sc.loc[k, 'tier']}** | {sc.loc[k, 'score']}/9 |")
        L.append("")
    if not sc.empty:
        L.append("## Robustness scorecard\n")
        L.append("Nine independent checks, each catching a different way a backtest can mislead. The "
                 "pre-registered verdict above is check 1; the others are descriptive and never change it. "
                 "A strategy worth trusting should pass most of them, not just one number from one window.\n")
        L.extend(scorecard_lines(sc, res))
        L.append("")

    if suite.get("sensitivity"):
        L.append("## Parameter sensitivity (development period only)\n")
        L.append("A real effect should hold across nearby parameters, not just at one lucky setting.\n")
        for strat, rows in suite["sensitivity"].items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            L.append(f"**{strat}** — dev Sharpe range {df.dev_sharpe.min():.2f} to {df.dev_sharpe.max():.2f} "
                     f"(median {df.dev_sharpe.median():.2f}, {len(df)} settings)\n")
            L.append(df.to_markdown(index=False, floatfmt=".2f"))
            L.append("")

    L.append("## Figures\n")
    for f in ["equity_curves", "drawdowns", "dev_vs_holdout", "sharpe_ci_holdout", "sharpe_ci_full",
              "breakeven_costs", "ml_monthly_ic", "correlations_holdout", "rolling_sharpe_3y"]:
        if (fig_dir / f"{f}.png").exists():
            L.append(f"![{f}](figures{tag}/{f}.png)\n")

    L.append("## Strategy definitions\n")
    L.append("| Strategy | What it does | Source |")
    L.append("|---|---|---|")
    for k, v in res.items():
        L.append(f"| {k} | {v.get('description', '')} | {v.get('reference', '')} |")

    path = out_dir / f"RESULTS{tag}.md"
    path.write_text("\n".join(L) + "\n")
    return path
