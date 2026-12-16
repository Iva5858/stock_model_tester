# Pre-registration v8: eight more ideas (trials 184–191)

Written 2026-12-16, before any v8 code or result. The owner asked for "5 or 10 more creative" strategies as extra candidates. Each rule, parameter and pass criterion below is fixed now. Each strategy gets one development backtest and one look at the 2018+ holdout, through the suite sweep (`configs/alpha/suite_v8.yaml`). Changes after this date are logged under Deviations and count as extra trials.

**Common protocol:** the same as v4–v7.
- Development 2000–2017, holdout 2018 onward.
- Signal at close *t*, trade at close *t+1*.
- Costs: 5 bps a side on `sp500_pit`, 2 bps on SPY. Borrow 50 bps a year on shorts.
- No parameter grids (`sensitivity: false`). The parameters below are the only ones run.
- Prior suites v3–v7 count toward the multiple-testing bar.

**Pass criteria:** the v4 rules, unchanged.
- **Long-only stock:** holdout alpha vs `equal_weight` with Newey-West t ≥ 2.0, *and* holdout Sharpe above SPY's.
- **SPY timing:** holdout Sharpe above SPY's *and* holdout max drawdown no worse than SPY's.
- **Market-neutral:** holdout Sharpe ≥ 0.5 and PSR ≥ 0.95.
- A pass with development Deflated Sharpe < 0.5 is "promising, not established".

**What happens next, decided now:**
- A pass, or a near-miss, goes to a simulated paper account. A near-miss means holdout Sharpe within 0.05 of SPY's for timing, or alpha t ≥ 1.5 for long-only.
- A holdout Sharpe below 0.30 is archived.
- Nothing goes to real money on the strength of this suite.

Why these eight: none duplicates a tested rule (see `docs/STRATEGIES.md`). Each uses data already in the pipeline: prices, the `earnings_ear` provider from v4, the `fundamentals` provider from v4, and the NYSE calendar.

## 1. `peer_momentum`: trial 184 (long-only, `sp500_pit`)

**Idea:**
- Investors are slow to price news about economically linked firms (Cohen & Frazzini 2008, customer–supplier links). "Connected-firm momentum" built from shared links predicts returns (Ali & Hirshleifer 2020).
- With no free link data, peers are defined by return co-movement.

**Rule:**
- At each month's rebalance (`rebalance_mask(..., "M")`), for every `eligible` member, use daily close-to-close returns over the last 252 sessions through *t*. Pairs need at least 200 common observations.
- Find the 10 other eligible members with the highest correlation to it.
- Score = the equal-weight average of those 10 peers' 21-session returns (t−20 … t). The stock's own return is not used.
- Long the top decile of scores, equal weight, held to the next rebalance.

## 2. `size_lead_lag`: trial 185 (long-only, `sp500_pit`)

**Idea:**
- Large firms' prices adjust to industry news first; small firms in the same industry follow with a lag (Lo & MacKinlay 1990; Hou 2007, "Industry information diffusion and the lead-lag effect").

**Rule:**
- At each weekly rebalance (`"W"`), within each GICS sector (`panel.sectors`; "Index" excluded), rank eligible members by 63-session median dollar volume, a size proxy.
  - Leaders = the top third.
  - Laggers = the bottom third.
- Sector signal = the leaders' equal-weight 5-session return minus SPY's 5-session return.
- Hold the laggers of the 2 sectors with the highest signal, equal weight, but only sectors whose signal is > 0.
- If no sector qualifies, hold 100% SPY.

## 3. `friday_drift`: trial 186 (long-only, `sp500_pit`, requires `earnings_ear`)

**Idea:**
- Investors are less attentive on Fridays. The immediate reaction to earnings released then is weaker and the later drift stronger (DellaVigna & Pollet 2009, "Investor Inattention and Friday Earnings Announcements", JF).

**Rule:**
- An EAR value stored on date *s* has its event day d0 = the session before *s* (provider convention: EAR is known at d0+1).
- Take events whose d0 is a Friday (`weekday() == 4`) and whose EAR ≥ +2%.
- Buy at the next close (engine lag) and hold while the event is within its last 60 sessions.
- Each active name gets 5% of capital, up to 20 names. If more are active, keep the 20 most recent events; ties are broken by larger EAR.
- Unused capital goes to SPY.
- Diagnostic only, not a trial: the same rule on non-Friday events, reported for comparison.

## 4. `momentum_state`: trial 187 (long-only, `sp500_pit`)

**Idea:**
- Momentum profits occur almost entirely after up markets. After down markets, momentum crashes (Cooper, Gutierrez & Hameed 2004; Daniel & Moskowitz 2016).

**Rule:**
- At each monthly rebalance, compute SPY's total return over the last 504 sessions (24 months) through *t*.
- If it is > 0, hold the `momentum` book with its registered defaults: 12-1 momentum, top decile, equal weight, long-only.
- Otherwise hold the `equal_weight` book.
- Weights come from those two registered strategies unchanged.

## 5. `magic_formula`: trial 188 (long-only, `sp500_pit`, requires `fundamentals`)

**Idea:**
- Buy good businesses at cheap prices: rank on earnings yield plus return on capital (Greenblatt 2006). This is closely related to quality-minus-junk and profitability-value combinations (Novy-Marx 2013).
- It differs from `quality_value`, which used gross profitability and book-to-market z-scores: this rule is a rank sum of earnings yield and ROA with a concentrated 30-name book.

**Rule:**
- At each monthly rebalance, take eligible members.
  - Exclude Financials and Utilities, as Greenblatt does.
  - Require `earnings_yield` > 0 and a non-missing `roa`.
- Rank by `earnings_yield` (descending) and by `roa` (descending), and add the two ranks.
- Hold the 30 names with the lowest rank sum, equal weight. Ties are broken by higher earnings yield.

## 6. `max_lottery`: trial 189 (market-neutral, `sp500_pit`)

**Idea:**
- Investors overpay for lottery-like stocks. Stocks with the highest maximum daily return over the past month earn lower future returns (Bali, Cakici & Whitelaw 2011, "Maxing out", JFE).

**Rule:**
- At each monthly rebalance, MAX = the largest daily close-to-close return over the last 21 sessions through *t*, for eligible members.
- Long the bottom decile of MAX and short the top decile, equal weight, dollar-neutral (100% long, 100% short).

## 7. `opex_week`: trial 190 (SPY timing, `spy`)

**Idea:**
- Returns are higher during the week of monthly option expiration, as hedges are unwound and market makers rebalance (Stivers & Sun 2013, "Returns and option activity over the option-expiration week for S&P 100 stocks", JBF).

**Rule:**
- Earn SPY's close-to-close returns on the trading sessions of the Monday–Friday calendar week that contains the month's third Friday. A holiday simply removes its session.
- Hold T-bills otherwise.
- The calendar is public in advance, so the target is set ahead with the same `earn_days` helper as `turn_of_month`.

## 8. `halloween`: trial 191 (SPY timing, `spy`)

**Idea:**
- "Sell in May and go away": equity returns from November to April are much higher than from May to October, in most markets and over centuries (Bouman & Jacobsen 2002, AER; Jacobsen & Zhang 2018).

**Rule:**
- Earn SPY's returns on every session whose date is in November through April.
- Hold T-bills on sessions in May through October.
- Targets are set ahead with `earn_days`.

## Expected outcome, written down now

- Most of these should fail. Public anomalies decay after publication (McLean & Pontiff 2016), and the luck bar after 183 trials is about 1.1 development Sharpe.
- `halloween` and `opex_week` hold SPY only part of the time. They can only pass on risk-adjusted terms: higher Sharpe and a smaller drawdown than SPY.
- The long-only books must beat `equal_weight` on alpha, and no earlier long-only book has done that convincingly.

## Deviations

Implementation readings, written before the holdout run. None changes a parameter; each picks the most literal reading where the rule left a detail open.

- **`peer_momentum`:** a stock gets a score only when all 10 peers have a correlation (≥ 200 common observations in the 252-row window ending at *t*) and a 21-session return. Otherwise it is not ranked.
- **`size_lead_lag`:** removed members with no known sector are labelled "Unknown" in `panel.sectors`. That is not a GICS sector, so they are excluded like "Index". Thirds are cross-sectional percentile ranks of the 63-session median dollar volume: leaders > 2/3, laggers ≤ 1/3. A sector needs at least one leader and one lagger. With two qualifying sectors, all their laggers share one equal-weight book. The 5-session return is close *t* over close *t−5*.
- **`friday_drift`:**
  - d0 is the panel session before the storage date, so an EAR stored on the Tuesday after a Monday holiday has d0 = Friday.
  - If a stock has a newer qualifying event, its 60-session hold restarts from that event.
  - The eligibility filter applies on every held day, as in the other event books.
  - The non-Friday diagnostic runs as a reference config, `friday_drift[friday=False]`, which is not counted as a trial.
- **`momentum_state`:** the 24-month SPY return uses the adjusted (total-return) close. While SPY has fewer than 504 sessions in the panel (the panel starts 2000-01-03, so until early 2002), the state is undefined and the rule's "otherwise" branch holds `equal_weight`.
- **`magic_formula`:**
  - Removed members with an "Unknown" sector are not excluded, because only known Financials and Utilities are.
  - Ranks use average ranks for ties.
  - If fewer than 30 names qualify, all qualifying names are held.
- **`max_lottery`:** the legs are 100% long and 100% short (200% gross), as written. Earlier market-neutral books used 50/50. Borrow (50 bps a year) is charged on the full 100% short.
- **`opex_week`, `halloween`:** they use the same NYSE holiday calendar as `turn_of_month`. One-off closures (2001-09-11 week, 2012 Hurricane Sandy, days of mourning) are not modelled, as in v3.
