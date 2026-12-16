# Pass standard from suite v11 on, and a retest of every earlier strategy

_Written and committed on 2026-12-16, before any of the numbers below were computed. It is a
pre-registration: the rules, the tiers and the retest analysis are fixed here, and any later change
is logged as a deviation at the end of this file._

## Why

Until v10, a strategy passed on one number: its Sharpe ratio (or alpha t-statistic) over the
whole 2018+ holdout, against SPY. A single number over nine years can be carried by one lucky year
(rd_intensity's 2026), one crash (COVID), or a strategy that worked in 2018–2021 and has since
stopped. The nine-check robustness scorecard (`evaluation/alpha_report.py`, `SCORECARD_CHECKS`)
tests each of those failure modes separately. From suite v11 it decides the verdict.

## The nine checks (unchanged from `SCORECARD_CHECKS`)

1. **holdout_rule:** passes its category's v4 holdout rule (long-only: alpha vs equal weight
   t ≥ 2 and Sharpe > SPY; timing: Sharpe > SPY and drawdown no worse; market-neutral:
   Sharpe ≥ 0.5 and PSR ≥ 0.95).
2. **dev:** beat SPY's Sharpe in development (2000–2017, from the strategy's first trade).
3. **consistent:** rolling 3-year Sharpe ≥ SPY's in at least 60% of the windows.
4. **not_one_year:** holdout Sharpe still ≥ SPY's with its best year against SPY removed.
5. **recent:** last 3 years: Sharpe ≥ SPY's.
6. **ex_crash:** holdout without the COVID crash (2020-02-19 → 2020-04-30): Sharpe ≥ SPY's.
7. **costs:** break-even cost ≥ 3× the assumed cost.
8. **factors:** full-period Fama-French-6 alpha t ≥ 2.
9. **luck:** development Deflated Sharpe ≥ 0.95.

All Sharpe ratios are on excess returns over T-bills. **A check that cannot be computed counts as
failed** under the binding standard. The descriptive scorecard keeps showing it as "–".

## Tiers (binding from v11)

| Tier | Rule | What it earns |
|---|---|---|
| **WINNER** | Checks 1–7 all pass **and** at least one of 8 (factors) and 9 (luck) passes, i.e. ≥ 8/9 with only factors or luck allowed to fail | A paper account at once; eligible for real money after 3 months of paper trading and the go-live gate |
| **PROMISING** | Checks 1 (holdout rule) and 7 (costs) pass **and** ≥ 7/9 in total | A paper (shadow) account only; re-scored every suite; never real money on this tier alone |
| **FAIL** | anything else | No account. Archived as before if holdout Sharpe < 0.30 |

Why these mandatory checks:
- **WINNER** must survive every way a backtest is known to mislead us here: one window, one
  year, one crash, decay and costs.
- **Factors and luck** may fail one at a time, because the Deflated Sharpe bar rises with every
  trial we run (207 so far). Requiring it alone would make passing impossible by construction.
- **PROMISING** needs the old pre-registered rule plus costs, because a strategy that loses its
  edge to trading costs is not a strategy.

Mechanics:
- A suite opts in with `pass_standard: scorecard_v11` in its YAML.
- Its report then shows the tier as the verdict.
- Suites v4–v10 keep the rule they were pre-registered under; their tiers are shown alongside as
  description only.

## Retest of every earlier strategy

**1. Rescore.**
- Every strategy from suites v4–v9 gets a tier in `docs/research/SCORECARD.md`.
- The 19 v3 strategies (trend_sma … pca_stat_arb) were run on today's S&P 500 constituents
  (survivorship-biased), so they are **re-run once on `sp500_pit`** (suite id
  `suite_retest_v3`, config `configs/alpha/retest_v3.yaml`), with the same parameters and
  categories:
  - timing: trend_sma, vol_target, trend_vol, turn_of_month, overnight;
  - long-only: sector_momentum, sector_trend, momentum, residual_momentum, high_52w, low_vol,
    momentum_lowvol, ml_ranker;
  - market-neutral: momentum_ls, low_vol_ls, ml_ranker_ls, managed_momentum, st_reversal,
    pca_stat_arb.
- v1/v2 forecasting models are not strategies with a return series and cannot be scored.
- The retest's trials are re-runs, not new ideas. No later suite lists it in `prior_suites`,
  because `suite_v3_main` already counts them.

**2. What a "rescued" strategy means.**
- Every holdout year has already been looked at. A strategy that failed its old rule but reaches
  WINNER or PROMISING on the rescore is a **candidate for a forward paper test**, not a
  confirmed winner.
- It gets a shadow account. Its verdict is decided by paper trading days after today.

**3. Does the scorecard pick better than one number?** The test that decides whether the new
standard is worth having:
- **Population:** every non-reference strategy in v4–v9 plus `suite_retest_v3`. Duplicate labels
  keep the earliest suite's run.
- **Selection uses development data only** (up to 2017-12-31), so it can be judged on the holdout:
  - D1 dev Sharpe ≥ SPY's;
  - D2 rolling 3-year Sharpe ≥ SPY's in ≥ 60% of dev windows;
  - D3 dev Sharpe ≥ SPY's without its best dev year;
  - D4 the last 3 dev years (2015–2017) Sharpe ≥ SPY's;
  - D5 dev without the 2008 crash (2007-10-09 → 2009-03-09) Sharpe ≥ SPY's;
  - D6 dev Deflated Sharpe ≥ 0.95.

  Costs and factors are left out: they are computed over the full period and would leak the
  holdout.
- **Rules compared:**
  - **naive** = D1 only (the old way, one number);
  - **dev scorecard** = at least 5 of D1–D6.
- **Outcome:** holdout Sharpe minus SPY's holdout Sharpe (excess returns). A "hit" is an outcome
  ≥ 0.
- **Reported:** for each rule, the number selected, the hit rate and mean outcome among the
  selected and the rejected. Also the Spearman rank correlation between the outcome and (a) the
  dev score (0–6) and (b) the dev Sharpe gap alone.
- **Reading:**
  - The scorecard "picks better" if its selected hit rate is above naive's **and** its Spearman
    correlation is above the dev-Sharpe gap's.
  - With about 70 strategies this is evidence, not proof; no significance test is claimed.
  - If it does not pick better, that is reported as the result, and the tiers are revisited in
    a logged deviation before v11 runs.

## Deviations

(none yet)
