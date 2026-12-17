# Active strategies

A living reference for every **active** strategy in the registry: what it is, how it trades, why it might work, what the evidence says and where it stands now. `python run.py alpha list` shows the same set; `--all` adds the archived ones.

**Honest status (2026-12-16):** across suites v3–v10 (215 backtested trials, plus 2 forward-only), **one strategy has passed its pre-registered out-of-sample test: `rd_intensity` (v9)**. Its pass is fragile: it rests largely on 2026, it is a concentrated R&D-heavy book (about 18 names), and its development Deflated Sharpe is only 0.59. It is being forward paper-traded, not traded with money. `credit_timing` (v6) formally passed the timing rule, but only by 0.002 Sharpe. Nine near-misses (`dividend_increase`, `corr_timing`, `trend_vol_panic`, `credit_timing`, `yield_curve_timing`, `breadth_timing`, and from v10 `rd_broad`, `low_accruals`, `oil_timing`) are also paper-traded with no real money. Suite v10 had no pass.

## How strategies are evaluated

| Item | Rule |
|---|---|
| "Active" | Registered and not archived (`archived = True` / `strategy/library/archive/`). Archived strategies stay registered, so old suites reproduce exactly. |
| Development period | Start of data (2000-01-05, or later when a data source starts later) → 2017-12-31. All design and parameter choices are made here. |
| Holdout | 2018-01-02 → 2026-12-15, run **once** per suite by `alpha sweep`. |
| Execution | Signal at close *t*, trade at close *t+1*, earn from *t+2*. Weights drift between rebalances. |
| Costs | 5 bps one-way (stocks), 2 bps (SPY / sector ETFs); short borrow 50 bps/yr; leverage at T-bill + 100 bps; cash earns the 13-week T-bill. Sharpe is on excess return over T-bills. From v4: −30% delisting return when a held name's prices end early. |
| Universe | v3 stock strategies ran on `sp500` (today's members, entered at "date added"; **survivorship-biased**). v4–v9 ran on `sp500_pit` (point-in-time membership since 1996, removed names included where free prices exist). The news strategies use `sp500_etfs` (`sp500_pit` plus SPY and the 11 sector ETFs). SPY and sector-ETF strategies have no survivorship bias. |
| Pre-registration | From v4 on, rules, parameters and pass criteria are written down before coding ([v4](research/PREREGISTRATION_v4.md), [v5](research/PREREGISTRATION_v5.md), [v6](research/PREREGISTRATION_v6.md), [v7](research/PREREGISTRATION_v7.md), [v8](research/PREREGISTRATION_v8.md), [v9](research/PREREGISTRATION_v9.md), [v10](research/PREREGISTRATION_v10.md), [news](research/PREREGISTRATION_news.md)). v3 was not pre-registered. Changes after results are "Deviations" and count as extra trials. |
| Pass criteria (v4+) | **Long-only stock:** holdout alpha vs `equal_weight`, Newey-West t ≥ 2.0, **and** Sharpe above SPY's. **SPY timing:** Sharpe above SPY's **and** max drawdown no worse than SPY's. **Market-neutral:** Sharpe ≥ 0.5 and PSR ≥ 0.95. A pass with development Deflated Sharpe < 0.5 is only "promising, not established". |
| Pass standard (v11+) | From suite v11 the nine-check robustness scorecard decides the verdict ([PASS_STANDARD.md](research/PASS_STANDARD.md)). **WINNER:** the pre-registered rule plus development, consistency, best-year, last-3-years, ex-COVID and cost checks all pass, and factor alpha or deflated Sharpe passes (≥ 8/9). It gets a paper account, and real money only after 3 months of paper trading and the go-live gate. **PROMISING:** the pre-registered rule and costs pass, ≥ 7/9 in total. It gets a paper account only. Everything else fails. Suites v4–v10 keep their own rules. Under the v11 tiers, `rd_intensity` and `trend_vol_panic` are PROMISING, nothing is a WINNER, and `credit_timing` would fail: its edge sits in the COVID crash. |
| Multiple testing | 215 backtested trials (v3 156 + v4 13 + v5 7 + v6 4 + v7 1: `vol_reversal`, trial 182 + v8 8: trials 184–191 + v9 16: trials 192–207 + v10 10: trials 208–217); the best development Sharpe expected from luck alone is **1.18**. `news_regime` (181) and `news_movers` (183) are forward-tested only, so 217 trials in all. The v3 retest (`suite_retest_v3`) re-runs old trials and adds none. |

Benchmark on the holdout: SPY Sharpe 0.59, CAGR 12.9%, max drawdown −34%.

## Summary

Dev / holdout numbers come from `results/alpha/suite_v{3,4,5,6,7,8,9,10}_main/configs/<label>/metrics.json`. The suite is in brackets; v3 stock numbers are on the biased `sp500` universe and marked †.

| Strategy | Category | Universe | Rebalance | Dev Sharpe | Holdout Sharpe | Holdout max DD | Status |
|---|---|---|---|---:|---:|---:|---|
| `news_regime` | LLM research + rule | sp500_etfs (stocks, 11 sector ETFs, SPY) | twice daily (open, close) | – | – | – | **Paper trading (simulated, from 2026-12-16).** Forward test only: an LLM cannot be honestly backtested |
| `news_movers` | LLM research + rule (short-term) | sp500_etfs | twice daily (open, close) | – | – | – | **Paper trading (simulated, from 2026-12-16).** Forward test only |
| `vol_reversal` | Short-term stock (price only) | sp500_pit | daily (events) | 0.41 [v7] | 0.35 | −57% | **Failed** (alpha vs equal weight t −0.4); forward-tested as the control for `news_movers` |
| `buy_hold` | Benchmark | SPY | never | 0.30 | 0.59 | −34% | Benchmark |
| `equal_weight` | Benchmark | sp500_pit | monthly | 0.56 [v4] | 0.49 | −40% | Benchmark (alpha baseline for long-only tests) |
| `combo` | Combo | SPY + sp500_pit | when any component rebalances | – | – | – | **Paper trading (Alpaca paper)**; no backtest in any suite |
| `trend_vol_panic` | SPY timing | SPY | daily, banded | 0.39 [v4] | 0.71 | −31% | **Near-miss, paper trading.** Formal pass does not count (holdout-informed) |
| `corr_timing` | SPY timing | SPY (signal from sp500_pit) | monthly | 0.43 [v5] | 0.59 | −30% | **Near-miss, paper trading.** Ties SPY's Sharpe |
| `credit_timing` | SPY timing | SPY (signal from FRED BAA10Y) | daily, on change | 0.41 [v6] | 0.59 | −22% | **Near-miss, paper trading (shadow only).** Formal pass by 0.002 Sharpe; DSR 0.00 |
| `yield_curve_timing` | SPY timing | SPY (signal from FRED T10Y3M) | on change | 0.37 [v9] | 0.57 | −24% | **Near-miss, paper trading (shadow only).** Sharpe 0.02 below SPY |
| `breadth_timing` | SPY timing | SPY (signal from sp500_pit) | daily, on change | 0.41 [v9] | 0.57 | −21% | **Near-miss, paper trading (shadow only).** Sharpe 0.02 below SPY |
| `oil_timing` | SPY timing | SPY (signal from FRED DCOILWTICO) | monthly, on change | 0.28 [v10] | 0.55 | −34% | **Near-miss, paper trading (shadow only).** Sharpe 0.04 below SPY; no drawdown benefit |
| `cot_timing` | SPY timing | SPY (signal from CFTC COT) | weekly, on change | 0.30 [v9] | 0.53 | −24% | Failed (Sharpe 0.06 below SPY) |
| `claims_timing` | SPY timing | SPY (signal from FRED ICSA) | weekly, on change | 0.45 [v9] | 0.42 | −34% | Failed |
| `lunar` | SPY timing | SPY | calendar | 0.31 [v9] | 0.33 | −20% | Failed (invested half the time) |
| `vrp_timing` | SPY timing | SPY | monthly | 0.60 [v6] | 0.54 | −34% | Failed |
| `vol_target` | SPY timing | SPY | daily, banded | 0.39 [v3] | 0.57 | −20% | Failed to beat SPY; kept (building block, risk control) |
| `trend_vol` | SPY timing | SPY | daily, banded | 0.63 [v3] | 0.46 | −18% | Failed; kept (building block of `trend_vol_panic`) |
| `panic_buyer` | SPY timing | SPY | on change | 0.28 [v4] | 0.63 | −43% | Failed (drawdown); holdout-informed; kept (panic rule reference) |
| `vix_term` | SPY timing | SPY | on change | 0.55 [v4] | 0.44 | −28% | Failed |
| `turn_of_month` | SPY timing | SPY | calendar | 0.29 [v3] | 0.37 | −9% | Failed to beat SPY |
| `sector_momentum` | Sector ETF | 9 sector ETFs | monthly | 0.45 [v3] | 0.66 | −32% | Best v3 holdout, but CI [0.13, 1.27], alpha t = 0.9 |
| `dividend_increase` | Long-only stock | sp500_pit | on change (daily) | 0.40 [v5] | 0.61 | −38% | **Near-miss, paper trading.** Alpha vs EW t = 1.5 |
| `momentum` | Long-only stock | sp500_pit | monthly | 0.42 [v5] | 0.49 | −37% | Failed; kept (baseline) |
| `residual_momentum` | Long-only stock | sp500 † | monthly | 0.54 [v3] | 0.51 | −37% | No edge (v3 only, biased universe) |
| `low_vol` | Long-only stock | sp500 † | monthly | 0.69 [v3] | 0.46 | −36% | No edge (v3 only, biased universe) |
| `momentum_lowvol` | Long-only stock | sp500 † | monthly | 0.65 [v3] | 0.44 | −34% | No edge (v3 only, biased universe) |
| `ml_ranker` | Long-only stock (ML) | sp500_pit | monthly | 0.43 [v4] | 0.43 | −41% | Failed; signal decaying |
| `ml_ranker_fund` | Long-only stock (ML) | sp500_pit | monthly | 0.46 [v4] | 0.52 | −42% | Failed (alpha t = 0.6) |
| `quality_value` | Long-only stock | sp500_pit | monthly | 1.19 [v4] | 0.39 | −45% | Failed; clearest example of decay |
| `insider_cluster` | Long-only stock | sp500_pit | monthly | 0.37 [v4] | 0.44 | −42% | Failed |
| `earnings_drift` | Long-only stock | sp500_pit | on change (daily) | 0.62 [v4] | 0.45 | −38% | Failed |
| `dividend_month` | Long-only stock | sp500_pit | monthly | 0.51 [v4] | 0.46 | −41% | Failed |
| `seasonality` | Long-only stock | sp500_pit | monthly | 0.54 [v4] | 0.45 | −43% | Failed |
| `frog_in_pan` | Long-only stock | sp500_pit | monthly | 0.51 [v5] | 0.43 | −35% | Failed |
| `earnings_season` | Long-only stock | sp500_pit | on change (daily) | 0.29 [v5] | 0.40 | −35% | Failed (115× turnover) |
| `overnight_momentum` | Long-only stock | sp500_pit | monthly | 0.51 [v5] | 0.38 | −36% | Failed |
| `volume_shock` | Long-only stock | sp500_pit | weekly | 0.42 [v5] | 0.33 | −43% | Failed (73× turnover) |
| `payout_yield` | Long-only stock | sp500_pit | monthly | 1.07 [v6] | 0.50 | −49% | Failed (alpha t = 0.4); dev-to-holdout decay |
| `sue_drift` | Long-only stock | sp500_pit | monthly | 1.00 [v6] | 0.44 | −38% | Failed (alpha t = −0.2); dev-to-holdout decay |
| `size_lead_lag` | Long-only stock | sp500_pit | weekly | 0.61 [v8] | 0.56 | −31% | Failed (alpha vs equal weight t = 0.9); 84× turnover |
| `momentum_state` | Long-only stock | sp500_pit | monthly | 0.47 [v8] | 0.48 | −37% | Failed (alpha t = 0.6); same as `momentum` |
| `magic_formula` | Long-only stock | sp500_pit | monthly | 0.76 [v8] | 0.42 | −41% | Failed (alpha t = −0.3); dev-to-holdout decay |
| `friday_drift` | Long-only stock | sp500_pit | on change (daily) | 0.40 [v8] | 0.35 | −33% | Failed (alpha t = −0.9); worse than the non-Friday control |
| `rd_intensity` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 1.21 [v9] | 0.81 | −35% | **PASS (fragile), paper trading (simulated).** Alpha vs equal weight t = 2.4; carried by 2026 |
| `cash_profitability` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 1.03 [v9] | 0.59 | −31% | Failed (alpha t = 1.1); dev-to-holdout decay |
| `split_drift` | Long-only stock | sp500_pit (splits 2007+) | on change (daily) | 0.28 [v9] | 0.54 | −36% | Failed (alpha t = 0.8) |
| `long_term_reversal` | Long-only stock | sp500_pit | monthly | 0.46 [v9] | 0.30 | −56% | Failed (alpha t = −1.0); just above the archive bar |
| `rd_broad` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 1.11 [v10] | 0.71 | −33% | **Near-miss, paper trading (simulated).** Alpha vs equal weight t = 1.98; overlaps `rd_intensity` |
| `low_accruals` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 0.88 [v10] | 0.63 | −44% | **Near-miss, paper trading (simulated).** Alpha vs equal weight t = 1.5 |
| `gross_profitability` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 0.97 [v10] | 0.38 | −39% | Failed (alpha t = −0.5); dev-to-holdout decay |
| `asset_growth` | Long-only stock | sp500_pit (XBRL, 2010+) | monthly | 1.05 [v10] | 0.42 | −43% | Failed (alpha t = −0.4); dev-to-holdout decay |
| `wiki_attention` | Long-only stock | sp500_pit (pageviews, 2015+) | monthly | 1.05 [v10, 2016–17 only] | 0.40 | −39% | Failed (alpha t = −0.7); 18× turnover |

**Market-neutral:** none active. Every long-short strategy had a holdout Sharpe below 0.30 and was archived, including the five new v9 books (EDGAR events, FINRA short volume, betting against beta). The `long_short=True` settings of `momentum`, `low_vol` and `ml_ranker` still exist as parameters (v3 holdout −0.14, −0.52, 0.22).

Common conventions in the rules below:
- **Monthly** = decided at the close of the first trading day of each month. **Weekly** = first session of each ISO week.
- **Eligible** = an index member on that date with prices on at least 95% of the last 252 sessions.
- "Top decile" = equal weight over the top 10% of eligible names by score.

---

## Combo (deployed)

### `combo`
- **What:** One book holding a fixed-weight blend of registered strategies. The default is the three near-misses at 1/3 each: `dividend_increase`, `corr_timing`, `trend_vol_panic`.
- **How it trades:** Each component generates its own targets, which are held between its rebalances. Combined target = Σ weight × component target. A combined row is emitted whenever any component rebalances. The book starts only once every component has a target. Positions in the same name net out; SPY appears in all three components. A component that did not rebalance is reset from its drifted weights to its last target, so turnover is slightly higher than running the books separately. Weights must sum to 1, and components must be close-to-close.
- **Why it might work:** Forecast combination with weights fixed in advance usually beats picking one model, because it diversifies estimation error (Timmermann 2006; rpaper_1, Turgay 2025). The three components trade different mechanisms: dividend drift, correlation risk premium, and trend/volatility with a panic override.
- **Evidence:** None in the pre-registered suites. A combo backtest now would be post-holdout, because the components were picked from holdout results. Forward paper results are the only valid test.
- **Status / deployment:** `trading/deploy/accounts/alpaca_paper_nearmiss.yaml` is an **Alpaca PAPER** account trading a $50k sleeve of a $100k paper account. Each component also runs alone in a local simulated "shadow" account ($50k sleeve, the same as the Alpaca account so whole-share rounding is comparable; filled at official closes, no broker): `shadow_dividend_increase.yaml`, `shadow_corr_timing.yaml` and `shadow_trend_vol_panic.yaml`. `shadow_credit_timing.yaml` (v6) runs alone and is not part of the combo, whose weights were fixed before v6. All five accounts apply the production risk overlay, which was **not** part of the pre-registered backtests:
  - 15% per-name stop with a 21-session re-entry cooldown;
  - 10% per-name cap, with SPY and the sector ETFs exempt;
  - 25% drawdown breaker (21 sessions in cash), 5% daily-loss halt, 30% catastrophic stop;
  - long-only, gross ≤ 1.0, whole shares.

  [RISK_OVERLAY.md](research/RISK_OVERLAY.md) tested this overlay on development data only.

  **Execution change (2026-12-17):** Alpaca paper filled only 1 of 25 market-on-close orders on 2026-12-16 (the rest expired), so the account sat in cash. It now sends plain market orders in the 15:00–15:48 ET window (`orders.close_order: market`) and fills at the price then, not at the close. The 2026-12-17 orders were replaced by hand with the same quantities as market orders (journal event `manual_order_fix`). The strategy rule is unchanged; the shadow accounts still fill at the close.

---

## LLM research (forward test only)

### `news_regime` — paper trading, simulated
- **What:** An AI research agent reads the news, politics and geopolitics twice a day and writes a structured brief. Traditional quant checks (trend, momentum, volatility, quality, value) then vet every company and sector it flags, and a fixed rule combines the two into positions: the index, sector ETFs and single stocks.
- **How it trades:**
  - **Agent** (`trading/deploy/research_agent.py`): Claude Opus 5.5 through headless Claude Code on the owner's subscription, with web search and fetch only, run by launchd.
    - **Morning brief (05:45 ET):** overnight markets and futures; US politics and policy (tariffs, Congress, regulation, elections); geopolitics (wars, US-China, sanctions, energy); global central banks and macro; commodities and supply chains; company news; today's calendar. Traded at the open with market-on-open orders.
    - **Midday brief (13:45 ET):** what changed since the morning. Traded at the close.
    - Each brief has a risk score and confidence, a stand-down flag, scores for all 11 sector ETFs, up to 25 S&P 500 stocks with dated catalysts, events, a full report and sources.
    - A **watchlist** across daily, weekly, monthly and yearly horizons is carried forward every run (new / ongoing / escalating / fading / resolved / dropped), so long-running themes are tracked for months.
    - The agent never sizes or places trades.
  - **Rule:** the agent supplies information; traditional quant checks vet it; a position needs both.
    - Stand-down or a stale brief (more than 3 days old) means cash.
    - Exposure = 0.5 × agent tone (clip(0.5 + 0.5 × risk × confidence, 0, 1)) + 0.5 × market quant view (SPY trend × volatility scale).
    - 40% of exposure goes to up to 10 stocks. Each needs positive news (score × confidence ≥ 0.2) and must pass the quant check:
      - above its 200-day average;
      - top half of index members on a composite of 12-1 momentum, low volatility, gross profitability and earnings yield.
      
      Stocks are ranked on both views.
    - 30% goes to up to 3 sector ETFs with positive news, top-half 6-month momentum and an uptrend.
    - The rest goes to SPY. Long only.
  - **Retirement:** permanent liquidation and stop at a 5% loss or a 10% drawdown of the sleeve. Only a human can re-enable it.
- **Why it might work:** LLM readings of news headlines predicted next-day returns in Lopez-Lira & Tang (2023). Media tone predicts market returns (Tetlock 2007). Multi-agent LLM traders are an active research line (TradingAgents, Xiao et al. 2024). The evidence is young, concentrated in small caps, and decays, so this is a screening test.
- **Evidence:** none yet. There is no backtest by design: the model already knows what happened after any past date. It is judged on the forward record only, with criteria fixed in [PREREGISTRATION_news.md](research/PREREGISTRATION_news.md) (first review after 126 trading days). Trial 181.
- **Status:** Paper trading in `news_regime_sim.yaml` ($50k simulated). Each brief is posted to Discord and saved in `data/research/`.

### `news_movers` — paper trading, simulated (short-term)
- **What:** Short-term trades in volatile stocks after big one-day moves. The research agent decides whether each move was news-driven.
- **How it trades:**
  - **The list:** code computes the big movers among the most volatile 30% of S&P 500 names, |move| ≥ max(4%, 2.5σ). The morning brief gets the previous session's movers; the midday brief gets today's, from live Alpaca prices.
  - **The agent's job:** for each mover it reports whether a dated news item explains the move, and whether that news is fundamental (earnings, guidance, M&A, regulatory or legal, product, management) or not (sector sympathy, analyst notes, flows, no news).
  - **Rule:**
    - a drop without fundamental news is a rebound buy, held 5 sessions;
    - a jump on fundamental news that the agent expects to drift is held 10 sessions;
    - everything else is skipped.
    
    Each name is 5%, at most 20 names, the rest SPY. Stand-down means cash.
  - **Execution:** morning picks trade at the open, midday picks at the close.
  - **Retirement:** permanent at −5% / −10% drawdown.
- **Why it might work:** no-news moves reverse while news moves drift (Chan 2003). Liquidity provision pays most in volatile names and times (Nagel 2012). An LLM is a scalable news classifier (Lopez-Lira & Tang 2023).
- **Evidence:** none yet. Forward test only (trial 183). Its control is `vol_reversal`, which buys every big drop with no news filter. Typically 0–6 movers qualify a day, so the account is mostly SPY with a few short-term names.
- **Status:** Paper trading in `news_movers_sim.yaml` ($50k simulated).

### `vol_reversal` — failed, forward-tested as a control
- **What:** Buy sharp one-day drops in volatile S&P 500 names for a 5-day rebound. Price only, no news filter.
- **How it trades:** daily. A one-day return ≤ −max(4%, 2.5σ_63) in the most volatile 30% of eligible members triggers a buy at the next close, held 5 sessions at 5% each (at most 20 names, largest standardised drops first). The rest goes to SPY.
- **Why it might work:** short-term reversal is a liquidity premium, highest for non-news moves in volatile stocks (Nagel 2012; Da, Liu & Schaumburg 2014).
- **Evidence:** v7: dev 0.41, holdout 0.35 vs SPY 0.59, max DD −57%, alpha vs equal weight t = −0.4 (vs SPY −4.4%/yr, t −1.1), 47× turnover, 33 bps break-even. **FAIL.**
- **Status:** forward-tested in `vol_reversal_sim.yaml` ($50k simulated, close only), as pre-registered, as the no-news-filter control for `news_movers`. Expect the retirement rule to trigger in a sell-off.

---

## Benchmarks

### `buy_hold`
- **What:** 100% SPY, never rebalanced. This is the benchmark every strategy has to beat.
- **How it trades:** Buys SPY on the first valid date and holds it.
- **Evidence:** Dev Sharpe 0.30 (max DD −55%); holdout Sharpe 0.59, CAGR 12.9%, max DD −34%.
- **Status:** Benchmark.

### `equal_weight`
- **What:** 1/N across every eligible S&P 500 member (DeMiguel, Garlappi & Uppal 2009).
- **How it trades:** Monthly, equal weight over all eligible names.
- **Why it matters:** It is the survivorship-bias yardstick and the alpha baseline in the long-only pass test. On the biased v3 `sp500` universe it showed a Fama-French-6 "alpha" of 2.5%/yr (t = 3.8) where the true value should be about zero. On `sp500_pit` the holdout Sharpe falls from 0.58 to 0.49.
- **Evidence:** sp500_pit: dev 0.56, holdout 0.49, max DD −40%. (v3 sp500 †: 0.62 / 0.58 / −38%.)
- **Status:** Benchmark.

---

## SPY timing

All trade only the SPY column (T-bills otherwise), so they have no survivorship bias.

### `trend_vol_panic` — near-miss, paper trading
- **What:** Holds SPY while it is above its 200-day average, scaled down when markets are volatile, but stays fully invested for three months after a panic sell-off day (`trend_vol` plus a panic override).
- **How it trades:**
  - Base exposure = `trend_vol` raw exposure (below).
  - **Panic day:** SPY close ≤ 85% of its 252-session high (min 126 sessions) **and** VIX ≥ 30.
  - For that day and the next 62 sessions (a new panic day restarts the window), exposure = max(base, 1.0). No leverage.
  - A new target is issued only when exposure moves by more than 0.10.
- **Why it might work:** `trend_vol` sells after crashes and misses V-shaped rebounds. Buying when forced sellers are providing liquidity has been rewarded historically (Nagel 2012).
- **Evidence:** Holdout Sharpe 0.71 vs SPY 0.59, max DD −31% vs −34%, so it formally **passed** v4. That pass **does not count**: the rule was designed after seeing the 2020 and 2025 crashes, which are inside the holdout (v4 Deviation 13, logged before the run). Development Sharpe is 0.39 with max DD −50%, worse than plain `trend_vol` (0.63 / −18%). Dev DSR 0.00.
- **Status:** Near-miss, paper trading only (in `combo` and in its shadow account). Judged on forward results.

### `corr_timing` — near-miss, paper trading
- **What:** Full SPY exposure when average stock correlation is high; half exposure otherwise.
- **How it trades:**
  - Monthly, compute ρ̄ = average pairwise correlation of daily returns among eligible `sp500_pit` members over the last 63 sessions. It comes from the equal-weight index variance, (σ²_ew − mean σ²_i / N) / ((mean σ_i)² − mean σ²_i / N), and needs at least 20 names.
  - SPY 1.0 if ρ̄ is above its own expanding median (at least 756 sessions of history), else 0.5 SPY / 0.5 T-bills.
  - Fully invested about 43% of months.
- **Why it might work:** Average correlation is a priced risk. High correlation means less diversification is available, so investors demand, and later earn, higher market returns (Pollet & Wilson 2010).
- **Evidence:** Dev 0.43; holdout 0.59 (equal to SPY), max DD −30% vs −34%, about 0.8× turnover a year. **FAIL**, because the rule needs Sharpe *above* SPY's. Pre-registered in v5 before any v4 result was seen.
- **Status:** Near-miss, paper trading (in `combo` and in its shadow account). Not to be tuned.

### `credit_timing` — near-miss, paper trading (shadow only)
- **What:** Full SPY exposure while corporate credit spreads are calm; half exposure when they are widening.
- **How it trades:**
  - Daily, read the Baa − 10-year Treasury spread (FRED `BAA10Y`), lagged one session.
  - SPY 1.0 when the spread is at or below its 126-session moving average, else 0.5 SPY / 0.5 T-bills.
  - Trades only when the state changes (about 4× turnover a year in the holdout).
  - The pre-registered series was the high-yield OAS, which FRED only serves from 2023, so BAA10Y substitutes (v6 deviation 1).
- **Why it might work:** Credit markets price default risk sooner than equities. Widening spreads lead recessions and equity weakness (Gilchrist & Zakrajšek 2012; Philippon 2009).
- **Evidence:** Dev 0.41 (SPY 0.30 in the same window). Holdout Sharpe 0.592 vs SPY 0.590, max DD −22% vs −34%, volatility 13.4% vs 19.1%. The v6 rule ("Sharpe above SPY, drawdown no worse") is met, but the gap is noise: 95% CI [0.00, 1.23], dev DSR 0.00. The real effect is a smaller drawdown, not a better Sharpe.
- **Status:** Near-miss, paper trading in `shadow_credit_timing.yaml` ($50k simulated). Not added to `combo` (fixed before v6). Not to be tuned.

### `yield_curve_timing` — near-miss, paper trading (shadow only)
- **What:** Cuts SPY to 30% for a year after the yield curve un-inverts.
- **How it trades:**
  - Daily, read the 10-year minus 3-month Treasury spread (FRED `T10Y3M`), lagged one session, and take its 20-session average.
  - When that average crosses from below 0 to ≥ 0 after at least 20 sessions below 0, hold 30% SPY / 70% T-bills for 252 sessions. Otherwise 100% SPY.
  - Trades only when exposure changes (9 changes over 2000–2026, 0.3× turnover a year).
- **Why it might work:** Inversions precede recessions (Estrella & Mishkin 1998). Stocks usually keep rising while the curve is inverted; the danger comes when it re-steepens as the Fed cuts.
- **Evidence:** v9: dev 0.37 (SPY 0.30); holdout 0.57 vs SPY 0.59, max DD −24% vs −34%. **FAIL** by 0.02 Sharpe, so a pre-registered near-miss (within 0.05 of SPY). Very few signals: 2001, 2007–08, 2019–20 and 2025–26, so the evidence rests on about four episodes.
- **Status:** Near-miss, paper trading in `shadow_yield_curve_timing.yaml` ($50k simulated). Not to be tuned.

### `breadth_timing` — near-miss, paper trading (shadow only)
- **What:** Cuts SPY to 30% when fewer than 40% of S&P members are above their 200-day average.
- **How it trades:** Daily, breadth = the share of eligible `sp500_pit` members whose close is above their own 200-session average. Hold 100% SPY when breadth ≥ 0.40, else 30% SPY / 70% T-bills; trade only on change (about 4× turnover a year).
- **Why it might work:** Breadth is a classic practitioner risk gauge (Zweig 1986). A market held up by a few large names while most stocks are in downtrends is fragile. It differs from the SPY-only trend rules because it looks at every member.
- **Evidence:** v9: dev 0.41 (SPY 0.30); holdout 0.57 vs SPY 0.59, max DD −21% vs −34%. **FAIL** by 0.02 Sharpe; a pre-registered near-miss. Like the other timing near-misses, the real effect is a smaller drawdown, not a better Sharpe.
- **Status:** Near-miss, paper trading in `shadow_breadth_timing.yaml` ($50k simulated). Not to be tuned.

### `oil_timing` — near-miss, paper trading (shadow only)
- **What:** Halves SPY exposure for a month after oil prices rose.
- **How it trades:** At the first session of each month, r = WTI (FRED `DCOILWTICO`, lagged one session) at the end of the previous month / at the end of the month before − 1. Hold 50% SPY / 50% T-bills when r > 0, else 100% SPY; trade only on change (2.5× turnover a year).
- **Why it might work:** Rising oil predicts lower stock returns the next month, because investors under-react to oil news (Driesprong, Jacobsen & Maat 2008).
- **Evidence:** v10: dev 0.28 (SPY 0.30); holdout 0.55 vs SPY 0.59, max DD −34% (the same as SPY). **FAIL**, but within 0.05 Sharpe of SPY, so a pre-registered near-miss. Beat SPY in 2 of 9 holdout years; FF6 alpha −0.5% (t −0.6). Unlike the other timing near-misses it did not even cut the drawdown, so it is the weakest of them.
- **Status:** Near-miss, paper trading in `shadow_oil_timing.yaml` ($50k simulated). Not to be tuned.

### `vrp_timing`
- **What:** Full SPY exposure when the variance risk premium is high; half exposure otherwise.
- **How it trades:** Monthly, VRP = (VIX/100)² − realised variance of SPY over the last 21 sessions (annualised). SPY 1.0 when VRP is above its expanding median (at least 756 sessions), else 0.5 SPY / 0.5 T-bills.
- **Why it might work:** A high VRP means investors pay a lot for crash insurance, which predicts 1–6-month equity returns (Bollerslev, Tauchen & Zhou 2009).
- **Evidence:** Dev 0.60; holdout 0.54 vs SPY 0.59, max DD −34% (the same as SPY). **FAIL.**
- **Status:** Failed; kept (holdout above 0.30, so not archived).

### `vol_target`
- **What:** Scales SPY exposure to aim for a constant 15% annual volatility.
- **How it trades:** Exposure = min(0.15 / EWMA volatility (half-life 20 sessions, annualised), 1.0). It is evaluated daily and traded only when the target moves by more than 0.10.
- **Why it might work:** Volatility clusters but does not predict higher returns, so cutting exposure in high-volatility periods improves the risk-adjusted return (Moreira & Muir 2017).
- **Evidence:** v3: dev 0.39; holdout 0.57 vs SPY 0.59, at 0.7× the volatility and with max DD −20% vs −34%. Under 1× turnover a year. It is the most robust result in v3, but as **risk control**: it does not create return.
- **Status:** No edge over SPY. Kept as a building block (`trend_vol`, `trend_vol_panic`) and as a risk-control reference.

### `trend_vol`
- **What:** `vol_target` combined with a 200-day trend filter.
- **How it trades:** Raw exposure = vol-target exposure (15% target, half-life 20, max 1.0) × 1[SPY close > 200-day SMA]. Below the SMA it holds T-bills. A new target is issued only when exposure moves by more than 0.10.
- **Why it might work:** Time-series momentum (Faber 2007; Moskowitz, Ooi & Pedersen 2012) combined with volatility management (Moreira & Muir 2017; Harvey et al. 2018).
- **Evidence:** v3: dev 0.63 (max DD −18%); holdout 0.46 with max DD −18% (SPY −34%). It halves the drawdown but gives up return. Slow trend rules sold near the bottom of the V-shaped 2020 and 2025 crashes.
- **Status:** No edge. Kept as the base of `trend_vol_panic` and as a drawdown-control reference.

### `panic_buyer`
- **What:** SPY at 100%, levered to 150% after panic days.
- **How it trades:** Same panic-day definition as `trend_vol_panic`. Exposure is 1.5 for 63 sessions after a panic day (financed at T-bill + 100 bps) and 1.0 otherwise. It trades on changes only.
- **Why it might work:** Liquidity provision after forced selling earns a premium (Nagel 2012).
- **Evidence:** v4: dev 0.28 (max DD −73%); holdout 0.63 but max DD −43% vs −34%, so it **FAILS**. Like `trend_vol_panic` it is holdout-informed (v4 Deviation 13).
- **Status:** Failed. Kept because its panic window is the rule `trend_vol_panic` uses (`panic_window` in `vol_regime.py`).

### `vix_term`
- **What:** Holds SPY only while the VIX futures curve is in contango.
- **How it trades:** Daily. If the 5-day mean of VIX/VIX3M is below 1.0, hold 1.0 SPY; otherwise hold T-bills. It trades on changes only. VIX3M data begins in 2006 (the run's `vix3m_start` diagnostic; the pre-registration said 2007-12), so the development period effectively starts then. The strategy was invested about 90% of the time.
- **Why it might work:** Backwardation (short-term fear above long-term fear) flags high-risk regimes (Simon & Campasano 2014; Johnson 2017).
- **Evidence:** v4: dev 0.55; holdout 0.44 with max DD −28%. **FAIL**: the drawdown improved but Sharpe was below SPY's.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `turn_of_month`
- **What:** Holds SPY only around month-ends.
- **How it trades:** Holds SPY from the last trading day of each month through the first 3 trading days of the next, using an NYSE holiday calendar planned in advance. T-bills otherwise. About 24× turnover a year.
- **Why it might work:** Returns cluster at the turn of the month, plausibly because of payroll and pension flows (Ariel 1987; Lakonishok & Smidt 1988; McConnell & Xu 2008).
- **Evidence:** v3: dev 0.29; holdout 0.37 with max DD −9%. It is invested about 20% of the time, so the absolute return is low (holdout CAGR 5.4%).
- **Status:** No edge over SPY; kept (holdout ≥ 0.30).

### `claims_timing`
- **What:** Cuts SPY to 30% when weekly jobless claims rise 20% above their one-year low.
- **How it trades:** x = (4-week average of initial claims, FRED `ICSA`) / (its minimum over the prior 52 weeks) − 1, usable from the first session at least 5 days after the week ends. Hold 30% SPY when x ≥ 0.20, else 100%.
- **Why it might work:** Claims are the most timely recession indicator; this is a claims version of the Sahm (2019) rule.
- **Evidence:** v9: dev 0.45 (SPY 0.30); holdout 0.42 vs SPY 0.59, max DD −34% (no better than SPY). It de-risked in 2020 only after the crash and missed the rebound; alpha vs SPY t = −2.1. **FAIL.**
- **Status:** Failed; kept (holdout ≥ 0.30).

### `cot_timing`
- **What:** Halves SPY when speculators are unusually short S&P futures.
- **How it trades:** From the CFTC legacy Commitments of Traders report (E-mini S&P 500, contract 13874A), p = percentile of non-commercial net position / open interest within the trailing 156 reports, usable after the Friday release. 100% SPY when p ≥ 0.2, else 50%.
- **Why it might work:** Large speculators' index-futures positioning has been found to predict returns (Wang 2003).
- **Evidence:** v9: dev 0.30 (equal to SPY); holdout 0.53 vs SPY 0.59, max DD −24%. **FAIL**, and 0.06 below SPY, outside the near-miss band.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `lunar`
- **What:** Holds SPY only within ±7 days of a new moon.
- **How it trades:** New-moon times come from the mean synodic month (29.530588853 days) anchored at 2000-01-06 18:14 UTC, known in advance. SPY on sessions within ±7 calendar days of a new moon, T-bills otherwise; invested about 49% of sessions, 25× turnover a year.
- **Why it might work:** Yuan, Zheng & Zhu (2006) found returns around new moons higher than around full moons in 48 countries. A cheap, honest test of a popular claim.
- **Evidence:** v9: dev 0.31, holdout 0.33 vs SPY 0.59. Its Sharpe is about SPY's own (it is half-invested SPY), so there is no lunar effect. **FAIL.**
- **Status:** Failed; kept (holdout ≥ 0.30).

---

## Sector ETF

### `sector_momentum`
- **What:** Holds the 3 best-performing sector ETFs.
- **How it trades:** Monthly, rank the 9 SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY) on their 12-1 month return, close(t−21)/close(t−252) − 1. Hold the top 3 at equal weight.
- **Why it might work:** Much of stock momentum is industry momentum (Moskowitz & Grinblatt 1999). ETFs make this a survivorship-free check of momentum.
- **Evidence:** v3: dev 0.45; holdout 0.66 (the best in v3), max DD −32%, alpha vs SPY 2.6%/yr with t = 0.9, 95% CI [0.13, 1.27]. That is not evidence of an edge.
- **Status:** No significant edge; kept.

---

## Long-only stock books

All of these face the survivorship test: on the holdout they must beat `equal_weight` with alpha t ≥ 2. **Only `rd_intensity` (v9) did.** Numbers are on `sp500_pit` unless marked †.

### `rd_intensity` — pass (fragile), paper trading (simulated)
- **What:** Buys the S&P members that spend the most on R&D relative to their market value.
- **How it trades:**
  - Score = R&D expense (latest 10-K, XBRL `ResearchAndDevelopmentExpense`, or the excluding-acquired-IPR&D tag if larger) / market cap, among eligible members with R&D > 0. Values are usable from the session after the 10-K filing date and dropped after 18 months.
  - Monthly, long the top decile, equal weight: about 13 names in 2010–17 and 18 in 2018+, 2.7× turnover a year.
  - XBRL starts in 2009, so the first holding is June 2010 and the development period is 2010–2017.
- **Why it might work:** Accounting expenses R&D immediately, so R&D-heavy firms look expensive on earnings while the market under-values the intangible investment; they earn higher later returns (Chan, Lakonishok & Sougiannis 2001; Eberhart, Maxwell & Siddique 2004).
- **Evidence:**
  - v9: dev 1.21; holdout **0.81** vs SPY 0.59 (95% CI [0.21, 1.45]), CAGR 21% vs 13%, max DD −35% vs −34%. Alpha vs equal weight t = **2.4**, so it **PASSES** the long-only rule; break-even cost above 40 bps.
  - Full-period FF6 alpha 9.2%/yr (t = 3.4), with loadings on small size (0.23), conservative investment (0.35) and negative momentum (−0.20).
  - **Year by year** (vs SPY, percentage points): +2, +19, +7, +5, +13, −11, −25, +1, +74 for 2018–2026. It beat SPY in 7 of 9 holdout years and 7 of 8 development years, so the edge is not one lucky year.
  - **Why "fragile":** the losing years are deep. 2023–24, the mega-cap tech years, cost 36 points, so on 2018–2025 alone it roughly tied SPY. 2026 (+76% vs SPY +2%) decides the total; it includes Moderna's real 177% jump on 2026-08-19 after its Phase 3 melanoma-vaccine result with Merck. Its development Deflated Sharpe is 0.59 (below the 0.95 bar), and the book holds only about 18 names, so a few large wins move it.
- **Status:** Pass, paper trading in `rd_intensity_sim.yaml` ($50k simulated, from 2026-12-17). It has no retire rule: a 24%-volatility equity book would hit −5%/−10% on noise, so it is judged against SPY over time like the shadow accounts. Not to be tuned; real money only after a forward record.

### `rd_broad` — near-miss, paper trading (simulated)
- **What:** Buys the roughly 40 S&P members that spend the most on R&D relative to their market value: the same score as `rd_intensity`, but the top **quintile** instead of the top decile.
- **How it trades:** Monthly, long the top quintile of R&D / market cap among eligible members with R&D > 0, equal weight; 2.2× turnover a year.
- **Why it was tested:** A robustness check of the v9 pass. If the R&D effect is real it should survive a broader, less concentrated book. It was chosen after `rd_intensity` passed, with the holdout disclosed (PREREGISTRATION_v10).
- **Evidence:** v10: dev 1.11; holdout 0.71 vs SPY 0.59, max DD −33%. Alpha vs equal weight t = **1.98** (needs 2.0), so it **FAILS** by a hair and is a near-miss. FF6 alpha 5.6%/yr (t = 2.8). It beat SPY in 7 of 9 holdout years, with the same 2023–24 losses (−9, −21) and 2026 win (+44) as `rd_intensity`. It scores 6/9 on the scorecard (fails the rule, best-year and luck checks). The broader book keeps most of the edge, which supports the R&D effect being more than a few lucky names, but it is not independent evidence.
- **Status:** Near-miss, paper trading in `rd_broad_sim.yaml` ($50k simulated). Not to be tuned.

### `low_accruals` — near-miss, paper trading (simulated)
- **What:** Buys the firms whose earnings are most backed by cash flow (lowest accruals).
- **How it trades:** Accruals = (net income − operating cash flow) / assets from the latest 10-K XBRL (usable the session after filing, dropped after 18 months). Monthly, long the lowest decile, equal weight (about 49 names); 2.5× turnover a year.
- **Why it might work:** Investors over-weight the accrual part of earnings, so high-accrual firms underperform and low-accrual firms outperform (Sloan 1996; Hribar & Collins 2002).
- **Evidence:** v10: dev 0.88; holdout 0.63 vs SPY 0.59, max DD −44%. Alpha vs equal weight t = 1.5, so it **FAILS**; a pre-registered near-miss (t ≥ 1.5). FF6 alpha 2.9% (t = 1.7). Beat SPY in 4 of 9 holdout years; last 3 years slightly below SPY.
- **Status:** Near-miss, paper trading in `low_accruals_sim.yaml` ($50k simulated). Not to be tuned.

### `dividend_increase` — near-miss, paper trading
- **What:** Buys stocks after they raise their dividend by at least 10%.
- **How it trades:**
  - **Event:** an ex-dividend date whose cash amount is ≥ 1.10 × the previous ex-dividend amount, where the previous one was 20–400 days earlier. Amounts are yfinance split-adjusted, and special dividends count.
  - A non-session ex-date maps to the next session.
  - Each name is held for 60 sessions. The book is equal weight across held names, each capped at 10%, with any unfilled weight in SPY.
  - A new target is issued whenever the set of names changes. About 28 names on average; about 15× turnover a year.
  - Because of the 1-day lag the position is bought at the close of ex+1 (v5 Deviation 6, one session later than the written rule).
- **Why it might work:** Markets under-react to dividend increases, which signal management's confidence in future cash flows, so prices drift afterwards (Michaely, Thaler & Womack 1995).
- **Evidence:** v5: dev 0.40; holdout 0.61 (SPY 0.59), max DD −38% (SPY −34%). Alpha vs equal weight t = 1.5 (needs ≥ 2), so it **FAILS**. Full-period FF6 alpha −0.3% (t = −0.3): the return is mostly market, value and profitability exposure. Dev DSR 0.00.
- **Status:** Near-miss, paper trading (in `combo` and in its shadow account).

### `momentum`
- **What:** Buys the past year's winners, skipping the latest month.
- **How it trades:** Monthly. Score = close(t−21)/close(t−252) − 1. Top decile, equal weight.
- **Why it might work:** Investors under-react to news, so past winners keep outperforming for 3–12 months (Jegadeesh & Titman 1993).
- **Evidence:** v5 sp500_pit: dev 0.42, holdout 0.49, max DD −37%. (v3 sp500 †: 0.55 / 0.53.) In v3 the long-short version lost money (holdout −0.14).
- **Status:** No edge. Kept as a baseline and as the base of `frog_in_pan`.

### `residual_momentum`
- **What:** Momentum in the part of each stock's return the market does not explain.
- **How it trades:**
  - Monthly. Residual return = daily return − β × SPY return, with β estimated over a rolling 252 sessions and lagged one day.
  - Score = mean / standard deviation of residual returns over t−252…t−21.
  - Top decile, equal weight.
- **Why it might work:** Removing market exposure makes momentum less prone to crashes (Blitz, Huij & Martens 2011).
- **Evidence:** v3 sp500 †: dev 0.54, holdout 0.51, max DD −37%. Not re-run on `sp500_pit`.
- **Status:** No edge; kept. A point-in-time re-run would count as a new trial.

### `low_vol`
- **What:** Holds the least volatile stocks.
- **How it trades:** Monthly. Ranks on −(252-session daily volatility) and holds the **top quintile** (`quantile` 0.2) at equal weight.
- **Why it might work:** Leverage-constrained investors overpay for high-beta stocks, so low-risk stocks earn more per unit of risk (Ang et al. 2006; Frazzini & Pedersen 2014).
- **Evidence:** v3 sp500 †: dev 0.69, holdout 0.46, max DD −36%. In v3 the long-short version lost money (holdout −0.52). [RISK_OVERLAY.md](research/RISK_OVERLAY.md) has a sp500_pit development-only run (2003–2017, Sharpe 0.85), but that period differs from the suites.
- **Status:** No edge; kept.

### `momentum_lowvol`
- **What:** A two-factor blend of residual momentum and low volatility.
- **How it trades:** Monthly. Score = 0.5 × percentile rank(residual momentum) + 0.5 × percentile rank(−252-session volatility). Top decile, equal weight.
- **Why it might work:** The two factors are weakly correlated, so combining them diversifies (Asness, Moskowitz & Pedersen 2013).
- **Evidence:** v3 sp500 †: dev 0.65, holdout 0.44, max DD −34%.
- **Status:** No edge; kept.

### `ml_ranker`
- **What:** A gradient-boosted model that ranks stocks against each other each month.
- **How it trades:**
  - LightGBM (max_depth 4) on 18 features: momentum, reversal, volatility, beta, 52-week high, liquidity, skew and others. Features are rank-normalised across stocks each date.
  - Label = each stock's cross-sectional rank of its forward 21-day return, measured from the trade date.
  - Refit every January on an expanding, purged window: only rows whose label window had closed before the refit are used. First test year 2006.
  - Scores on the first trading day of each month. Top decile, equal weight.
  - Model code: `experiments/cross_sectional.py`.
- **Why it might work:** Relative (cross-sectional) forecasts cancel market noise, and trees capture interactions between features (Gu, Kelly & Xiu 2020; rpaper_2).
- **Evidence:** Full-sample monthly rank IC is 0.025 (t = 3.2), a real signal. It has decayed: 0.048 in 2006–11, 0.024 in 2012–17 and 0.011 (t = 0.9) in 2018–26. v4 sp500_pit: dev 0.43, holdout 0.43, max DD −41%. (v3 sp500 †: 0.67 / 0.59; about half of its v3 alpha was survivorship.)
- **Status:** No edge; kept (base of `ml_ranker_fund`).

### `ml_ranker_fund`
- **What:** `ml_ranker` with 8 point-in-time 10-K fundamentals added.
- **How it trades:**
  - Added features: gross profitability, ROA, accruals, asset growth, share issuance, book-to-market, earnings yield and sales growth.
  - Fundamentals come from SEC XBRL. Each value is usable from the first session after the filing date and dropped after 18 months.
  - Before XBRL coverage (2009–2011) the fundamentals are NaN, which the model treats as 0.
  - Same model, refit schedule and book as `ml_ranker`.
- **Why it might work:** Fundamentals carry information that prices lack (Gu, Kelly & Xiu 2020; Novy-Marx 2013; Fama & French 2015).
- **Evidence:** v4: dev 0.46, holdout 0.52, max DD −42%. Alpha vs equal weight t = 0.6, so it **FAILS**.
- **Status:** Failed; kept.

### `quality_value`
- **What:** A no-ML composite of four 10-K anomalies.
- **How it trades:**
  - Monthly. Score = average percentile rank of gross profitability, book-to-market, −asset growth and −share issuance.
  - Only names with all four inputs count, about 165 names (financials, utilities and REITs mostly lack cost of revenue).
  - Holds the top decile at equal weight, about 15 stocks. No book exists before XBRL coverage.
- **Why it might work:** The profitability, value, investment and issuance premia (Novy-Marx 2013; Fama & French 2015; Cooper, Gulen & Schill 2008; Pontiff & Woodgate 2008).
- **Evidence:** v4: dev **1.19** (max DD −26%), the best development record of any strategy here and the only dev DSR above 0.5 (0.59). Holdout 0.39, max DD −45%, below equal weight, so it **FAILS**. This is the textbook case of post-publication decay (McLean & Pontiff 2016).
- **Status:** Failed; kept (holdout ≥ 0.30).

### `insider_cluster`
- **What:** Buys stocks where insiders recently bought on the open market for non-routine reasons.
- **How it trades:**
  - Monthly. Picks names where at least one **opportunistic** officer or director made an open-market purchase (Form 4 code P) filed in the last 3 months.
  - Insiders who bought in the same calendar month in each of the prior 3 years count as routine and are excluded.
  - Equal weight, at most 10% per name, any unfilled weight in SPY. About 47 names on average.
  - SEC data starts in 2006, so the strategy holds SPY only before April 2006.
- **Why it might work:** Insiders trade on private information, and their non-routine trades carry the signal (Cohen, Malloy & Pomorski 2012; Lakonishok & Lee 2001).
- **Evidence:** v4: dev 0.37, holdout 0.44, max DD −42%. Alpha vs equal weight t = −0.6, so it **FAILS**.
- **Status:** Failed; kept.

### `earnings_drift`
- **What:** Buys stocks after unusually good earnings-announcement returns.
- **How it trades:**
  - The event day d0 is the first close reflecting an 8-K item 2.02 filing (accepted before 16:00 ET → that day, else the next session).
  - EAR = stock return − SPY return over d0−1…d0+1, known at the close of d0+1.
  - Enter if EAR is above the 80th percentile of all EARs in the trailing 252 sessions, and hold 60 sessions.
  - Equal weight across held names, with no SPY fill. About 52 names on average.
- **Why it might work:** Post-earnings-announcement drift: the market under-reacts to earnings news (Bernard & Thomas 1989; Brandt et al. 2008).
- **Evidence:** v4: dev 0.62, holdout 0.45, max DD −38%. Alpha vs equal weight t = −0.3, so it **FAILS**. The long-short version is archived.
- **Status:** Failed; kept.

### `dividend_month`
- **What:** Holds stocks expected to pay a dividend this month.
- **How it trades:** Monthly, held exactly over the calendar month. Buys every eligible name with an ex-dividend 3, 6, 9 or 12 months earlier, at equal weight.
- **Why it might work:** Dividend-seeking demand pushes prices up in the months a dividend is expected (Hartzmark & Solomon 2013).
- **Evidence:** v4: dev 0.51, holdout 0.46, max DD −41%. Alpha vs equal weight t = −0.3, so it **FAILS**. The long-short version is archived.
- **Status:** Failed; kept.

### `seasonality`
- **What:** Buys the stocks that have historically done best in the coming calendar month.
- **How it trades:** Monthly, held exactly over the calendar month. Score = the stock's average return in the same calendar month over the previous 20 years (at least 5 required). Top decile, equal weight.
- **Why it might work:** Stock returns show same-calendar-month persistence for decades (Heston & Sadka 2008).
- **Evidence:** v4: dev 0.54, holdout 0.45, max DD −43%. Alpha vs equal weight t = 0.0, so it **FAILS**. The long-short version is archived.
- **Status:** Failed; kept.

### `frog_in_pan`
- **What:** Momentum stocks whose gains came in many small steps rather than a few jumps.
- **How it trades:**
  - Monthly. PRET = return from t−252 to t−21.
  - Among the top PRET quintile, ID = sign(PRET) × (% negative days − % positive days) over the same window.
  - Hold the half with ID ≤ the median, at equal weight; at least 5 names are needed.
- **Why it might work:** Investors under-react to information that arrives continuously in small pieces (Da, Gurun & Warachka 2014).
- **Evidence:** v5: dev 0.51, holdout 0.43, max DD −35%. Alpha vs equal weight t = 0.3, so it **FAILS**.
- **Status:** Failed; kept.

### `earnings_season`
- **What:** Holds stocks around their expected next earnings announcement.
- **How it trades:**
  - Expected announcement E = the last 8-K item 2.02 event session + 63 sessions.
  - Targets are set on sessions E−5…E+1, so with the lag the position is held over closes E−3…E+2.
  - Equal weight, at most 10% per name, the rest in SPY. About 23 names on average.
  - Turnover is about 115× a year; break-even cost is 13 bps.
- **Why it might work:** The earnings-announcement premium: stocks earn more in weeks they are expected to report (Frazzini & Lamont 2007; Barber et al. 2013).
- **Evidence:** v5: dev 0.29, holdout 0.40, max DD −35%. Alpha vs equal weight t = −0.1, so it **FAILS**.
- **Status:** Failed; kept.

### `overnight_momentum`
- **What:** Buys stocks whose past returns came mostly overnight.
- **How it trades:** Monthly. Score = Σ ln(open_t / close_{t−1}) over t−252…t−21. Top decile, equal weight, SPY excluded.
- **Why it might work:** A "tug of war" between overnight and intraday investor clienteles makes overnight returns persistent (Lou, Polk & Skouras 2019).
- **Evidence:** v5: dev 0.51, holdout 0.38, max DD −36%. Alpha vs equal weight t = −0.1, so it **FAILS**. The long-short version is archived.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `volume_shock`
- **What:** Buys stocks with an unusual jump in trading volume.
- **How it trades:**
  - Weekly. Score = ln(mean volume over the last 5 sessions ÷ median volume over the 63 sessions before them).
  - Top decile, equal weight.
  - Turnover is about 73× a year; break-even cost is 18 bps.
- **Why it might work:** A volume shock raises a stock's visibility and investor base (Gervais, Kaniel & Mingelgrin 2001).
- **Evidence:** v5: dev 0.42, holdout 0.33, max DD −43%. Alpha vs equal weight t = −1.2, so it **FAILS**.
- **Status:** Failed; kept (holdout ≥ 0.30, only just).

### `payout_yield`
- **What:** Top decile by net payout yield from SEC filings.
- **How it trades:** Monthly. (Dividends + buybacks − share issuance) from the latest 10-K XBRL filing ÷ market cap. Usable only after the filing date; stale after 18 months. Top decile of eligible `sp500_pit` names, equal weight.
- **Why it might work:** Total net payout predicts returns better than dividend yield alone (Boudoukh, Michaely, Richardson & Roberts 2007).
- **Evidence:** Dev 1.07 (the luck bar is 1.10); holdout 0.50, max DD −49%, alpha vs equal weight t = 0.4. **FAIL.** The development window starts when XBRL filings begin, so it is short and excludes 2008.
- **Status:** Failed; kept.

### `sue_drift`
- **What:** Top decile by standardised unexpected earnings (post-earnings drift).
- **How it trades:** Monthly. SUE = (EPS this quarter − EPS four quarters ago) ÷ standard deviation of the last 8 such differences (at least 4), from XBRL diluted EPS. Usable after the filing; stale after 120 days. Top decile, equal weight.
- **Why it might work:** Prices under-react to earnings news and drift in its direction for months (Bernard & Thomas 1989; Livnat & Mendenhall 2006).
- **Evidence:** Dev 1.00; holdout 0.44, max DD −38%, alpha t = −0.2. **FAIL.** The same short XBRL development window as `payout_yield`, and the same decay as `quality_value`.
- **Status:** Failed; kept.

### `size_lead_lag`
- **What:** Buys a sector's smallest names after its biggest names have beaten SPY.
- **How it trades:**
  - Weekly (first session of each ISO week). Within each GICS sector, eligible names are split into thirds by 63-session median dollar volume, a size proxy. Removed members with no known sector are left out.
  - Sector signal = the top third's equal-weight 5-session return minus SPY's.
  - Holds the bottom third of the 2 sectors with the highest positive signal, all names at equal weight. With no positive sector, 100% SPY (about 4% of weeks).
  - About 84× turnover a year; break-even cost 23 bps.
- **Why it might work:** Large firms price industry news first and small firms in the same industry follow with a lag (Lo & MacKinlay 1990; Hou 2007).
- **Evidence:** v8: dev 0.61 (alpha vs SPY 10.8%, t 2.5; max DD −60%); holdout 0.56 vs SPY 0.59, max DD −31%. Alpha vs equal weight t = 0.9, vs SPY 3.2% (t 0.7), so it **FAILS**. Not a near-miss (that needs alpha t ≥ 1.5). Full-period FF6 alpha 6.4% (t 2.1), the only v8 rule with a factor-adjusted alpha, but turnover makes it cost-sensitive: Sharpe 0.43 at 10 bps. Dev DSR 0.02.
- **Status:** Failed; kept (holdout ≥ 0.30). Not to be tuned.

### `momentum_state`
- **What:** `momentum` after up markets, `equal_weight` after down markets.
- **How it trades:** Monthly. If SPY's return over the last 504 sessions (24 months) is positive, hold the registered `momentum` book (12-1, top decile, equal weight); otherwise hold `equal_weight`. Until SPY has 504 sessions of history (early 2002), it holds `equal_weight`. Momentum was held in about 78% of months.
- **Why it might work:** Momentum profits come almost entirely after up markets, and momentum crashes follow down markets (Cooper, Gutierrez & Hameed 2004; Daniel & Moskowitz 2016).
- **Evidence:** v8: dev 0.47 (`momentum` 0.42); holdout 0.48 vs `momentum` 0.49 and SPY 0.59, max DD −37%. Alpha vs equal weight t = 0.6, so it **FAILS**. In the holdout it is almost identical to plain `momentum`.
- **Status:** Failed; kept.

### `magic_formula`
- **What:** Greenblatt's "good companies at cheap prices", using earnings yield and return on assets.
- **How it trades:** Monthly. Eligible names outside Financials and Utilities, with earnings yield > 0 and a ROA from the 10-K fundamentals. Rank each on earnings yield and on ROA, add the ranks, and hold the 30 lowest sums at equal weight (ties: higher earnings yield). The fundamentals start with XBRL in 2009, so the book effectively starts in 2010. About 3.5× turnover a year.
- **Why it might work:** Cheap, profitable firms earn a premium (Greenblatt 2006; Novy-Marx 2013).
- **Evidence:** v8: dev 0.76 (2010–2017 in practice; max DD −25%); holdout 0.42, max DD −41%. Alpha vs equal weight t = −0.3, vs SPY −1.8% (t −0.5), so it **FAILS**. The same decay as `quality_value` and `payout_yield`. Dev DSR 0.17.
- **Status:** Failed; kept.

### `friday_drift`
- **What:** Post-earnings drift after good news released on a Friday.
- **How it trades:**
  - From `earnings_ear` (8-K item 2.02), take events whose event day d0 is a Friday and whose 3-day announcement return is ≥ +2%.
  - Buy at the next close and hold for 60 sessions, 5% per name, at most 20 names (the most recent events first). The rest is in SPY. About 15 names on average; 15× turnover a year.
- **Why it might work:** Investors pay less attention on Fridays, so the immediate reaction is weaker and the later drift stronger (DellaVigna & Pollet 2009).
- **Evidence:** v8: dev 0.40; holdout 0.35 vs SPY 0.59, max DD −33%. Alpha vs equal weight t = −0.9, so it **FAILS**. The pre-registered control, the same rule on non-Friday events, did better (dev 0.39, holdout 0.46). The Friday effect did not show up.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `cash_profitability`
- **What:** Buys the S&P members with the highest cash-based operating profitability.
- **How it trades:** CbOP = (operating income + R&D − ΔReceivables − ΔInventory + ΔPayables) / assets, from 10-K XBRL (missing R&D or Δ terms count as 0). Monthly, long the top decile, equal weight; about 35 names in 2018+.
- **Why it might work:** Cash-based profitability predicts returns better than accrual-based profitability and subsumes the accrual anomaly (Ball, Gerakos, Linnainmaa & Nikolaev 2016).
- **Evidence:** v9: dev 1.03 (2010–17); holdout 0.59, equal to SPY, max DD −31%. Alpha vs equal weight t = 1.1, so it **FAILS**. Full-period FF6 alpha 1.3% (t = 0.9): mostly market plus profitability exposure.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `split_drift`
- **What:** Buys stocks after a forward split and holds them for a year.
- **How it trades:** Yahoo split events (ratio > 1, cached from 2007). Buy at the next close and hold 252 sessions; 5% slots, at most 20 names, the rest in SPY (about 41% SPY on average).
- **Why it might work:** Splits signal management's confidence, and prices drift up for a year afterwards (Ikenberry, Rankine & Stice 1996; Desai & Jain 1997).
- **Evidence:** v9: dev 0.28 (2007–17); holdout 0.54 vs SPY 0.59, max DD −36%. Alpha vs equal weight t = 0.8. **FAIL.**
- **Status:** Failed; kept (holdout ≥ 0.30).

### `long_term_reversal`
- **What:** Buys the biggest long-term losers.
- **How it trades:** Score = −(return from t−1260 to t−252 sessions), skipping the most recent year. Monthly, long the top decile, equal weight (about 36 names).
- **Why it might work:** Investors over-react over several years, so long-term losers rebound (De Bondt & Thaler 1985).
- **Evidence:** v9: dev 0.46; holdout 0.30 vs SPY 0.59, max DD −56%. Alpha vs equal weight t = −1.0. **FAIL**, just above the archive bar.
- **Status:** Failed; kept (holdout 0.304 ≥ 0.30).

### `gross_profitability`
- **What:** Buys the S&P members with the highest gross profits relative to assets.
- **How it trades:** GP / assets from the latest 10-K XBRL (GrossProfit, else revenue − cost of revenue). Monthly, long the top decile, equal weight; 1.5× turnover a year.
- **Why it might work:** Gross profitability predicts returns as strongly as book-to-market (Novy-Marx 2013).
- **Evidence:** v10: dev 0.97; holdout 0.38 vs SPY 0.59, max DD −39%. Alpha vs equal weight t = −0.5. **FAIL**; last 3 years about zero Sharpe. Like `cash_profitability`, a strong 2010–17 result that did not carry over.
- **Status:** Failed; kept (holdout ≥ 0.30).

### `asset_growth`
- **What:** Buys the S&P members whose total assets grew least.
- **How it trades:** g = assets (latest 10-K) / assets (previous year's 10-K) − 1. Monthly, long the lowest decile, equal weight; 2.6× turnover a year.
- **Why it might work:** Fast-growing firms over-invest and underperform; low-growth firms outperform (Cooper, Gulen & Schill 2008).
- **Evidence:** v10: dev 1.05; holdout 0.42 vs SPY 0.59, max DD −43%. Alpha vs equal weight t = −0.4. **FAIL**: beat SPY in 2 of 9 holdout years (+27 in 2022, −24 and −25 in 2023–24).
- **Status:** Failed; kept (holdout ≥ 0.30).

### `wiki_attention`
- **What:** Buys the stocks whose Wikipedia pageviews rose most.
- **How it trades:** a = ln(mean daily views over the last 21 days) − ln(mean over the 126 days before), data through t − 1, from the Wikimedia pageviews API (July 2015+); 613 of 627 tickers mapped to articles through Wikidata. Monthly, long the top decile, equal weight; 18× turnover a year.
- **Why it might work:** Rising attention to a firm predicts higher subsequent returns (Moat et al. 2013; Behrendt, Peter & Zimmermann 2020).
- **Evidence:** v10: dev 1.05 over only 2016–17; holdout 0.40 vs SPY 0.59, max DD −39%. Alpha vs equal weight t = −0.7. **FAIL**: beat SPY in 3 of 9 holdout years, last 3 years Sharpe 0.13. Known limitation: renamed articles show a fake jump in views (about 1% of holdings).
- **Status:** Failed; kept (holdout ≥ 0.30).

---

## Archived

Rule (FINDINGS [§8](research/FINDINGS.md#8-archive)): a strategy is archived if every configuration tested in v3–v5 had a holdout Sharpe below **0.30**. The code lives in `strategy/library/archive/`, is still registered, and is hidden from `alpha list` unless `--all` is passed.

| Strategy | Holdout Sharpe | Why it failed |
|---|---:|---|
| `pca_stat_arb` | −0.74 | Real gross edge (0.89 Sharpe at 0 bps), but break-even cost is 4 bps at 104× turnover |
| `st_reversal` | −0.53 | Weekly reversal; break-even cost 2 bps at 89× turnover |
| `dividend_month_ls` | −0.52 | Long-short dividend month; negative in both periods |
| `earnings_drift_ls` | −0.30 | Short leg added nothing; costs dominate |
| `seasonality_ls` | −0.28 | Dev 0.13, holdout negative |
| `overnight_momentum_ls` | −0.12 | Dev −0.01; no long-short premium in large caps |
| `overnight` | −0.15 | SPY close→open; 504× turnover, break-even cost 1 bp |
| `fomc_drift` | −0.02 | Dev 0.61; the pre-FOMC drift disappeared after publication |
| `trend_sma` | 0.24 | Dev 0.75; a 200-day filter whipsawed in the V-shaped 2020/2025 crashes |
| `managed_momentum` | 0.14 | Vol-scaled long-short momentum; only about 0 in large caps |
| `sector_trend` | 0.24 | Dev 0.74; same trend-filter decay as `trend_sma` |
| `high_52w` | 0.28 | Dev 0.33; no edge |
| `peer_momentum` (v8) | 0.29 | Dev 0.25; momentum in the 10 most correlated peers, own return excluded; no spillover |
| `halloween` (v8) | 0.30 (0.298) | Dev 0.39; SPY November–April only, invested about half the time; just under the archive bar |
| `opex_week` (v8) | −0.41 | Dev 0.21; SPY in option-expiration week only; alpha vs SPY −5.9% (t −2.1) |
| `max_lottery` (v8) | −0.50 | Dev −0.14; long low-MAX, short high-MAX at 100/100; max DD −75% |
| `restatement_short` (v9) | 0.26 | Dev −0.48; short after 8-K item 4.02 restatements; only 0–3 events a year after 2008 |
| `late_filer_short` (v9) | 0.06 | Dev −0.09; short after NT 10-K / NT 10-Q; very few events in large caps |
| `earnings_delay` (v9) | −0.12 | Dev −0.31; late reporters short, early ones long; 35× turnover |
| `filing_size_change` (v9) | −0.60 | Dev −0.13; 10-K size-change "lazy prices" proxy; the size includes exhibits and XBRL, so it is too noisy |
| `short_volume` (v9) | −1.26 | Dev −0.79; FINRA abnormal short-volume decile book; no signal before costs (holdout Sharpe −0.27 at 0 bps), then about 4%/yr of costs at 70× turnover |
| `piotroski` (v9) | 0.14 | Dev 0.32; F ≥ 8 among cheap stocks held only 2–4 names, the rest SPY; alpha vs equal weight t −2.2 |
| `fomc_cycle` (v10) | 0.14 | Dev 0.64; SPY in even FOMC-cycle weeks only; beat SPY in 1 of 9 holdout years |
| `cfo_departure` (v10) | −0.17 | Dev −0.61; short for 60 sessions after an 8-K 5.02 CFO departure, hedged with SPY; about 63% classifier precision, no drift |
| `comment_letter_short` (v10) | −0.09 | Dev −0.85; short after SEC comment letters became public, hedged; FF6 alpha −5.2% (t −3.0) |
| `earnings_premium` (v10) | 0.12 | Dev 0.28; long the 10 sessions before expected earnings; alpha vs equal weight t −2.1 |
| `bab` (v9) | −0.22 | Dev 0.19; beta-neutral betting against beta at about 2.1× gross; low-beta stocks lagged in the 2018+ market; max DD −54% |

---

## Maintenance

Update this file **in the same commit** as any strategy change: a strategy is added, archived, re-tested (new suite or deviation), or deployed or undeployed in `trading/deploy/accounts/`. Take numbers only from `results/alpha/suite_*/configs/<label>/metrics.json` or the `docs/research/RESULTS*.md` reports, and keep the summary table, the per-strategy section and the archive table consistent. Future suites: list pre-registered strategies under a "Pending" heading until they run, then move them into their category with dev and holdout numbers and verdicts.
