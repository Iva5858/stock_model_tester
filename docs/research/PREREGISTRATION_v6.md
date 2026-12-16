# Pre-registration: strategy suite v6

**Written 2026-12-16, before any v6 code existed.** Rules, parameters and pass criteria are fixed. Changes after results go in "Deviations" and count as extra trials.

## Honesty note

v6 is designed after the v3–v5 holdout results were seen. To stop that knowledge leaking in, **none of these ideas is a variant of a tested strategy or a near-miss**. In particular, nothing combines or filters `dividend_increase`, `corr_timing` or `trend_vol_panic`. Each idea comes from a separate literature, with the setting its paper uses. The 2018+ holdout is used once, as before. Forward paper trading is the final test either way.

## Common protocol (as v5)

- **Periods:** development is the start of data → 2017-12-31; the holdout is 2018-01-01 → latest close, evaluated once by `alpha sweep`.
- **Universe:** `sp500_pit` for stock books; timing strategies trade the SPY column.
- **Engine:**
  - Lag 1; costs 5 bps (stocks) / 2 bps (SPY).
  - Borrow 50 bps; cash earns T-bills.
  - −30% delisting return.
- **Parameters:** no grids.
- **Outside data:** point-in-time. A daily macro series is usable from the close **after** its observation date (one-session publication lag). A filing is usable from the first close after its filing date.
- **Multiple testing:** prior suites v3–v5 count (`prior_suites: [suite_v3_main, suite_v4_main, suite_v5_main]`).

## Hypotheses and fixed rules

| # | Config label | Rule (fixed) | Expected sign / mechanism |
|---|---|---|---|
| 1 | `credit_timing` | Daily. HY = ICE BofA US High Yield option-adjusted spread (FRED `BAMLH0A0HYM2`, daily from 1996-12-31), lagged one session. SPY 1.0 when HY ≤ its 126-session moving average, else 0.5 SPY / 0.5 T-bills. Trades only when the exposure changes. | + : widening credit spreads lead equity weakness and recessions (Gilchrist & Zakrajšek 2012; Philippon 2009). |
| 2 | `vrp_timing` | Monthly (first session of the month). VRP = (VIX/100)² − realised variance, where realised variance = (252/21) × the sum of squared daily SPY log returns over the last 21 sessions. SPY 1.0 when VRP is above its expanding median (≥ 756 sessions of history), else 0.5. | + : the variance risk premium predicts equity returns at 1–6 month horizons (Bollerslev, Tauchen & Zhou 2009). |
| 3 | `sue_drift` | Monthly. Quarterly diluted EPS from SEC XBRL (10-Q and 10-K; Q4 = annual − Q1..Q3 when only annual is reported). SUE = (EPS_q − EPS_{q−4}) / std of the last 8 seasonal differences (at least 4 required). Usable from the first close after the filing date; stale after 120 days. Long the top decile of SUE among eligible names, equal weight. | + : post-earnings-announcement drift on standardised unexpected earnings (Bernard & Thomas 1989; Livnat & Mendenhall 2006). |
| 4 | `payout_yield` | Monthly. Net payout yield = (dividends paid + share repurchases − share issuance proceeds), from the latest 10-K cash-flow statement, ÷ market cap at the rebalance date. Usable from the first close after filing; stale after 18 months. Long the top decile, equal weight. | + : net payout yield predicts returns better than dividend yield (Boudoukh, Michaely, Richardson & Roberts 2007). |

4 configurations. Total Deflated-Sharpe trials: 176 + 4 = **180**.

## Pass criteria (same as v4/v5)

- **Long-only** (3, 4): alpha against `equal_weight` on the same universe, Newey-West t ≥ 2.0, **and** net Sharpe above SPY's.
- **SPY timing** (1, 2): net Sharpe above SPY's **and** max drawdown no worse than SPY's.

A holdout pass with a development Deflated Sharpe below 0.5 is "promising, not established". Either way the next step is forward paper trading.

## Deviations

Logged before any v6 holdout result was produced.

1. **`credit_timing`, data series (forced by data availability):** FRED serves the ICE BofA high-yield OAS (`BAMLH0A0HYM2`) only from 2023-12-18; ICE licensing limits it to about 3 years, and ALFRED vintages give the same window. The rule therefore uses **Moody's Baa corporate yield minus the 10-year Treasury (FRED `BAA10Y`, daily since 1986)** with the same 126-session moving-average rule. This is an investment-grade spread, not high yield; the mechanism (widening credit spreads → lower expected equity returns, Gilchrist & Zakrajšek 2012) is the same. The implementing agent ran the code on development data with `BAA10Y` as a functional check (dev Sharpe 0.41 vs SPY 0.30). No 2018+ number was computed. The provider is now named `credit_spread`.
2. **Macro lag:** a value observed on date d is first used at the first session strictly after d. If several observations fall before one session, the latest wins. Forward fill is limited to 5 sessions; with a staler series no target is emitted, so the book holds.
3. **`credit_timing`, moving average and ties:** the 126-session average is over panel sessions of the lagged series and includes today. A spread **at or below** the average is risk-on.
4. **`vrp_timing`, inputs and median:** uses that day's VIX close (the `vix_term` provider, which forward-fills up to 3 sessions) and SPY close-to-close log returns over a full 21-session window. The median is expanding, needs 756 valid values, and includes the current day. Risk-on means VRP is strictly above it. Rebalances happen on the first session of each month after the panel's first month.
5. **`sue_drift`, EPS "as first reported":** each fiscal quarter takes the value from the earliest filing that reports it (10-Q or 10-K; amendments only if they are the earliest source; 8-K facts are excluded). Quarters are 80–100-day durations and years 350–380 days. Where a quarter has no diluted EPS, basic EPS is used for that quarter.
6. **`sue_drift`, Q4:** Q4 = FY − Q1 − Q2 − Q3 only when no three-month Q4 had been filed by then. A derived Q4 is usable from the latest of the four filing dates. Restated inputs can make a derived Q4 noisy; that is accepted, not cleaned.
7. **`sue_drift`, SUE details:**
   - EPS is split-adjusted with splits after each filing date.
   - The std is over the seasonal differences of quarters q−1 … q−8 (current excluded; ddof=1); a zero std gives NaN.
   - Quarters are matched by period end ±20 days.
   - Only values filed by quarter q's filing date are used.
   - The latest fiscal quarter governs: a NaN latest quarter means no SUE.
   - The 120-day staleness runs from the filing date, inclusive.
8. **`payout_yield`:** only the three pre-registered cash-flow tags are used, each with an annual (300–400 day) duration. The fiscal year end is the latest Assets date in the filing. Amendment and staleness rules follow v4 deviation 9. Market cap uses the v4 split-safe method with its $100M–$10T bounds. Before XBRL coverage (2010–11) both books hold cash.
9. **Dev sanity numbers seen before the run** (allowed by protocol; development period only): `sue_drift` dev Sharpe 1.00 (2010-11 → 2017), `payout_yield` 1.07 (2010-03 → 2017). Both periods are short and fall in a bull market. No 2018+ number was computed.
