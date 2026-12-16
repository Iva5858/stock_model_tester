# Pre-registration v9: alternative data and scraped sources (trials 192–207)

Written 2026-12-16, before any v9 code or result. The owner asked for a broad, creative batch that uses scraped and alternative data, "everything is fair game". After 189 backtested trials with no genuine pass, this suite goes beyond prices and annual fundamentals:
- **SEC EDGAR filing metadata:** 8-K item codes, late-filing notices, earnings-release timing, 10-K sizes.
- **FINRA short-sale volume.**
- **Deeper XBRL accounting.**
- **Macro and positioning data:** FRED, CFTC.
- **Purely computed calendars.**

Every rule, parameter and pass criterion below is fixed now. Each strategy is backtested once on the 2018+ holdout through `configs/alpha/suite_v9.yaml`. Changes after this date go under Deviations and count as extra trials.

## Common protocol (same as v4–v8)

- **Periods:** development 2000–2017 (or from the first date the data exists); holdout 2018 onward.
- **Timing:** signal at close *t*, trade at close *t+1* (`execution_lag: 1`).
- **Costs:** 5 bps a side on `sp500_pit`, 2 bps on `spy`; 50 bps a year to borrow shorts. No parameter grids.
- **Point in time:** every data point is used only from the first session it was public:
  - **SEC filings:** from the session of acceptance if accepted before 16:00 ET on a trading day, otherwise from the next session. This is the `earnings_ear` rule.
  - **FINRA short-volume files** for day *d* (posted that evening): usable from session *d+1*.
  - **FRED weekly claims** for the week ending Saturday *S*: from the first session on or after *S + 5 days* (Thursday release).
  - **CFTC reports** (Tuesday positions, released Friday 15:30 ET): from the first session after the release Friday.
  - **Daily FRED series:** with a one-session lag.
- **Pass criteria (v4 rules):**
  - **Long-only stock:** holdout alpha vs `equal_weight` with Newey-West t ≥ 2.0, *and* holdout Sharpe above SPY's.
  - **SPY timing:** holdout Sharpe above SPY's *and* max drawdown no worse.
  - **Market-neutral:** holdout Sharpe ≥ 0.5 and PSR ≥ 0.95.
  - Development Deflated Sharpe < 0.5 means "promising, not established".
- **Afterwards:** a pass or near-miss goes to a simulated paper account. Near-miss means holdout Sharpe within 0.05 of SPY's for timing, alpha t ≥ 1.5 for long-only, or Sharpe ≥ 0.4 for market-neutral. A holdout Sharpe below 0.30 is archived. Nothing goes to real money on this suite alone.
- **Event books:** these use 5% slots, at most 20 names, and SPY filler where stated. When over the cap, the newest events are kept and ties go to the larger signal.
- **Market-neutral books:** these hold 50% long and 50% short unless stated, matching v3–v7.

---

## A. SEC EDGAR filing metadata (company submissions JSON, already cached for `earnings_ear`)

### 192 `restatement_short` (market-neutral)
- **Event:** an 8-K or 8-K/A whose items include **4.02**, "non-reliance on previously issued financial statements".
- **Evidence:** restatement announcements are followed by negative returns that continue after the announcement (Palmrose, Richardson & Scholz 2004, JAE; Hennes, Leone & Miller 2008, TAR).
- **Rule:** short the stock for the 120 sessions after the event session, −5% per name, at most 20 names. Hedge each short with +5% SPY.
- **Category:** market-neutral, at most 100% gross per side. With no events the book is in cash.

### 193 `late_filer_short` (market-neutral)
- **Event:** an **NT 10-K** or **NT 10-Q** filing, a notice that the periodic report will be late.
- **Evidence:** late filers have negative abnormal returns around and after the notice (Bartov & Konchitchki 2017, Accounting Horizons; Alford, Jones & Zmijewski 1994, JAE).
- **Rule:** short for 60 sessions, −5% per name, hedged with +5% SPY each, at most 20 names.

### 194 `earnings_delay` (market-neutral)
- **Evidence:** firms that report earnings later than their usual schedule tend to have bad news; early reporters tend to have good news (Johnson & So 2018, "Time Will Tell", JFQA; Bagnoli, Kross & Watts 2002).
- **Expected date:** for each 8-K item-2.02 event of a stock, take the 2.02 event 350–380 calendar days before it and add 364 days. That gives the expected date of the next same-quarter release, known a year in advance.
- **Late:** the session 5 sessions after the expected date has closed, and no new 2.02 event has occurred since expected − 30 days. Short −5% from that session until the stock reports or 40 sessions pass.
- **Early:** a 2.02 event arrives ≥ 5 calendar days before its expected date. Long +5% for 40 sessions from the event session.
- **Hedge:** SPY weight = −(sum of stock weights). Each leg holds at most 20 names.

### 195 `filing_size_change` (market-neutral)
- **Evidence:** firms whose annual reports change a lot from last year underperform; "lazy" non-changers outperform (Cohen, Malloy & Nguyen 2020, "Lazy Prices", JF). A free proxy for textual change is the change in the filing's total size.
- **Score:** for each 10-K (not 10-K/A), change = |ln(size_t / size_{t−1})|, where size is the submission's total size in bytes and *t−1* is the firm's previous 10-K. Usable from its filing session and valid for 12 months.
- **Rule:** at each monthly rebalance, among eligible members with a valid score, long the bottom quintile and short the top quintile, equal weight, 50/50.

## B. FINRA short-sale volume (Reg SHO daily files, scraped)

### 196 `short_volume` (market-neutral)
- **Data:** FINRA's daily short-sale volume files, `cdn.finra.org/equity/regsho/daily/{FNSQ,FNYX}shvolYYYYMMDD.txt`: the Nasdaq and NYSE trade reporting facilities, August 2009 onward. For each ticker and day, short ratio = Σ ShortVolume / Σ TotalVolume over the two files.
- **Evidence:** heavy short selling predicts negative returns (Diether, Lee & Werner 2009, RFS; Boehmer, Jones & Zhang 2008, JF). Raw ratios include market makers' routine shorting, so the signal is the stock's *abnormal* ratio.
- **Score:** abnormal short ratio = mean ratio over the last 5 available days − mean over the last 63 available days, through the day before *t*. Days with total volume < 10,000 shares are ignored, and at least 40 of the 63 must exist.
- **Rule:** weekly rebalance. Long the bottom decile and short the top decile, equal weight, 50/50.

## C. Deeper XBRL accounting (SEC company facts, cached)

The same point-in-time rule as the v4 `fundamentals` provider: values from a 10-K are usable from the first session after its filing date, forward-filled and dropped after 18 months. Flows are annual (FY) values. "Δ" means the change from the previous fiscal year's 10-K.

### 197 `cash_profitability` (long-only)
- **Evidence:** cash-based operating profitability predicts returns better than accrual-based profitability, and it subsumes accruals (Ball, Gerakos, Linnainmaa & Nikolaev 2016, JFE).
- **Score:** CbOP = (OperatingIncomeLoss + ResearchAndDevelopmentExpense − ΔAccountsReceivableNetCurrent − ΔInventoryNet + ΔAccountsPayableCurrent) / Assets.
  - A missing R&D or Δ term counts as 0.
  - OperatingIncomeLoss and Assets are required.
- **Rule:** monthly; long the top decile of eligible members, equal weight.

### 198 `piotroski` (long-only)
- **Evidence:** among cheap (high book-to-market) stocks, a 9-point financial-strength score separates winners from losers (Piotroski 2000, JAR).
- **F-score:** one point each for:
  1. ROA > 0
  2. operating cash flow (CFO) > 0
  3. ΔROA > 0
  4. CFO > net income
  5. Δ(LongTermDebtNoncurrent / Assets) < 0, where missing debt counts as 0
  6. Δ(AssetsCurrent / LiabilitiesCurrent) > 0
  7. share issuance ≤ 0, from the v4 `share_issuance` frame
  8. Δ gross margin > 0, where gross margin = GrossProfit / Revenues, or (Revenues − CostOfRevenue) / Revenues when GrossProfit is missing
  9. Δ asset turnover (Revenues / Assets) > 0

  A component whose inputs are missing scores 0.
- **Rule:** at each monthly rebalance, take eligible members in the top 30% of `book_to_market` with F ≥ 8. Equal weight, at most 10% per name; leftover weight goes to SPY.

### 199 `rd_intensity` (long-only)
- **Evidence:** firms with high R&D relative to market value earn high subsequent returns, because the market undervalues intangible investment (Chan, Lakonishok & Sougiannis 2001, JF).
- **Score:** ResearchAndDevelopmentExpense (latest FY) / market cap, among eligible members with R&D > 0. Market cap comes from the v4 fundamentals construction.
- **Rule:** monthly; long the top decile, equal weight.

## D. Macro, positioning and calendar timing (SPY vs T-bills)

### 200 `claims_timing` (timing)
- **Data:** FRED `ICSA`, initial jobless claims, weekly since 1967.
- **Evidence:** claims are a timely recession indicator, and recessions bring most equity drawdowns. This is the claims analogue of the Sahm (2019) rule.
- **Signal:** x = (4-week average of claims) / (minimum of that 4-week average over the prior 52 weeks) − 1, using only weeks already published.
- **Rule:** hold 30% SPY when x ≥ 0.20, otherwise 100%. Rebalance only when the exposure changes.

### 201 `yield_curve_timing` (timing)
- **Data:** FRED `T10Y3M`, the 10-year minus 3-month Treasury spread, daily since 1982.
- **Evidence:** inversions precede recessions (Estrella & Mishkin 1998). Equities usually keep rising after the inversion, and the danger comes when the curve re-steepens.
- **Rule:** 30% SPY for the 252 sessions after the 20-session average spread crosses from below 0 to ≥ 0, which counts only if it was below 0 for at least 20 sessions before. 100% SPY otherwise.

### 202 `cot_timing` (timing)
- **Data:** the CFTC legacy futures-only Commitments of Traders report, E-mini S&P 500 (CME), 1997 onward, annual historical files.
- **Evidence:** large speculators' positioning in index futures is a continuation signal (Wang 2003, Applied Financial Economics).
- **Signal:** p = percentile rank of the non-commercial net position (long − short) / open interest within the trailing 156 reports.
- **Rule:** hold 100% SPY when p ≥ 0.2, otherwise 50%.

### 203 `lunar` (timing)
- **Evidence:** returns around new moons are higher than around full moons, across 48 countries (Yuan, Zheng & Zhu 2006, JEF, "Are investors moonstruck?"). The moon's phase is known in advance.
- **Rule:** earn SPY's returns on sessions within ±7 calendar days of a new moon, and T-bills otherwise.
- **New-moon times:** computed from the mean synodic month (29.530588853 days) anchored at the new moon of 2000-01-06 18:14 UTC.

### 204 `breadth_timing` (timing, universe `sp500_pit`, trades SPY only)
- **Evidence:** market breadth (the share of stocks in uptrends) is a classic practitioner risk gauge (Zweig 1986). It differs from the SPY-only trend rules already tested because it looks at every member.
- **Signal:** breadth = the share of eligible members whose close is above their own 200-session average, through *t*.
- **Rule:** hold 100% SPY when breadth ≥ 0.40, otherwise 30%. Costs are those of `sp500_pit` (5 bps), which is conservative for SPY.

## E. Price and corporate-action anomalies not yet tested

### 205 `long_term_reversal` (long-only)
- **Evidence:** long-term losers outperform long-term winners (De Bondt & Thaler 1985, JF).
- **Score:** −(return from t−1260 to t−252 sessions), skipping the most recent year so momentum is excluded.
- **Rule:** monthly; long the top decile (the biggest long-term losers), equal weight. It needs 1260 sessions of history.

### 206 `bab` (market-neutral, betting against beta)
- **Evidence:** low-beta stocks have higher risk-adjusted returns because leverage-constrained investors bid up high-beta stocks (Frazzini & Pedersen 2014, JFE).
- **Beta:** β = ρ × σ_i / σ_m.
  - ρ is the correlation of overlapping 3-day log returns with SPY over 756 sessions, with at least 500.
  - σ is the daily volatility over 252 sessions.
  - The beta is shrunk: 0.6 β + 0.4.
- **Rule:** monthly.
  - Rank betas; weights are proportional to the rank's distance from the median. The low half is long and the high half short, each leg summing to 1 before scaling.
  - Scale the long leg by 1/β_L and the short leg by 1/β_H, so each leg has beta 1. The book is beta-neutral, as in the paper, so its gross can exceed 2.

### 207 `split_drift` (long-only)
- **Evidence:** stocks keep outperforming for a year after a forward split (Ikenberry, Rankine & Stice 1996, JFQA; Desai & Jain 1997).
- **Data:** split ex-dates come from Yahoo (`yf_splits`, cached), which are public on the ex-date.
- **Rule:** after a split with ratio > 1, buy from the next close and hold 252 sessions; 5% slots, at most 20 names, SPY filler.

---

## Expected outcome, written down now

- The luck bar after 189 trials is a development Sharpe of about 1.09, and 16 more trials raise it slightly.
- Published anomalies lose about half their returns after publication, and more in large caps (McLean & Pontiff 2016; Chen & Zimmermann 2022).
- The best chances are the alternative-data signals with frictions that keep them from being arbitraged away: short volume, earnings-timing delays and lazy filings.
- The calendar and moon rules are here as cheap, honest tests of popular claims. A failure there is informative too.

## Deviations

**Section A (192–195), implementation choices made before any backtest (2026-12-16).** None changes a registered rule; each picks the most literal reading where the text left a detail open.

- **192–195 (data):** filings come from the EDGAR submissions metadata. Tickers map to CIKs point in time: the CIK that filed the most insider (Form 4) rows under the ticker in each year since 2006, switching on the new CIK's first such filing; today's SEC map fills the rest. This recovers predecessor CIKs of holding-company reorganisations (XOM, DIS, CI, MDT, APA…) and the old owners of reused tickers (El Paso, Clear Channel, King Pharma…). All 627 `sp500_pit` price tickers are matched. Residual gaps: reorganisations before 2006, and Fannie Mae and Freddie Mac before their 2008 SEC registration.
- **192, 193, 195 (timing):** EDGAR stores no acceptance time before about 2002 (00:00 Eastern). Such filings count as accepted after the close of their filing date, so they start on the next session. Filings accepted before the first panel session are ignored, except 195, where they still set the score's 12-month validity.
- **192, 193 (cap ties):** all events carry the same signal, so ties at the 20-name cap on one session go by ticker order. A new qualifying filing restarts the holding window.
- **193 (forms):** only the forms `NT 10-K` and `NT 10-Q` count. `NT 10-K/A`, `NT 10-Q/A` and `NT 11-K` do not.
- **194 (events):** an earnings event is an 8-K or 8-K/A with item 2.02, deduplicated as in `earnings_ear`: a filing within 5 sessions of the last kept one is the same release. Item 2.02 exists only from August 2004, so the first expected dates fall in August 2005.
- **194 (dates):** dates are event sessions under the acceptance rule, and gaps are calendar days between them. When several releases fall 350–380 days before a release, the one closest to 364 days sets its expected date. For the late rule, every release *j* defines an expected date E = date_j + 364.
- **194 (late):** "the session 5 sessions after the expected date" is the 5th session strictly after E. "No new 2.02 since E − 30 days" is checked through that session's close.
- **194 (holding):** the short runs from that session and ends on the session of the next release, or after 40 sessions with the trigger session counted as the first. An early long is held on its event session plus 39 more.
- **194 (ties and overlap):** at the 20-name cap, early ties go to more days early and late ties to ticker order. A name that is both long and short nets to zero.
- **195 (forms):** `10-K405`, the 10-K variant used until 2003, counts as a 10-K. `10-KT` and `10-K/A` are excluded. "Previous 10-K" is the ticker's preceding 10-K whatever the gap.
- **195 (score):** the score is valid from the event session until the same date 12 months later. A newer 10-K replaces it.
- **195 (rebalance):** monthly, on the first session of each month, using the repo's `rebalance_mask` and `quantile_weights`. Quintiles need at least 25 valid names; the book is 0.5 long and 0.5 short.
- **195 (data observation, no change):** the size is the whole submission including exhibits. First-time XBRL filers in 2009–2011 therefore show large size changes.

- **196 (ambiguity resolutions, before any backtest):**
  - "Available days" are FINRA file days (days with a published file, i.e. trading days in the data). The 5-day and 63-day windows count file days; within each, the mean is over the stock's valid days (total volume ≥ 10,000 shares, summed over FNSQ + FNYX). The 63-day mean needs ≥ 40 valid days; the 5-day mean needs ≥ 1.
  - The value at session *t* is the score of the last file day strictly before *t* (the d+1 rule). It is dropped when that file day is more than 10 calendar days old (a data gap or the end of the cache).
  - Symbols: FINRA's `BRK.B` / `BF/B` / `BRK B` map to the panel's `BRK-B` (`.`, `/` and spaces become `-`). Only tickers ever in `sp500_pit` are cached.
  - Book: eligible members (`eligible`, SPY excluded) with a score; rebalance on the first session of each ISO week (`rebalance_mask("W")`); `quantile_weights(-score, long_short=True)` gives the 50/50 equal-weight bottom/top decile. It is empty when fewer than 50 names are valid, as for every decile book.
  - Data coverage, known before any backtest: the full download covers 2009-08-05 to 2026-12-15 (4,368 file days, both venues every day). The signal covers about 95–96% of priced `sp500_pit` members in 2010–2013 and above 99% from 2018. The gaps are mainly renamed tickers before their rename (FINRA used the old symbol, e.g. DPS→KDP, PCLN→BKNG, COH→TPR, HCN→WELL, CBG→CBRE; no rename map is applied) and thinly traded shares whose FINRA volume is often below 10,000 (NVR, GHC).

Implementation choices, all made from the rule text and data quality before any return was computed:

- **197–199, tag mapping.** Revenues, net income, CFO, Assets, GrossProfit and CostOfRevenue are the v4 `fundamentals` fields:
  - revenue is the largest of the five v4 revenue tags;
  - cost of revenue is CostOfRevenue, else CostOfGoodsAndServicesSold, else CostOfGoodsSold;
  - gross profit is GrossProfit, else revenue − cost, which is the rule's gross-margin fallback.
  
  The new items use exactly the named tags, with one exception, R&D (next entry).
- **197, 199, R&D tag.** R&D is the larger of `ResearchAndDevelopmentExpense` and `ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost` in the same 10-K. Some filers put only acquired in-process R&D under the first tag: J&J reports $0.1–1.8B there against about $15B of R&D. The change adds 13 firms that use only the second tag.
- **197, 198, Δ.** Δ is the current 10-K state minus the previous fiscal year's 10-K state, including that year's amendments. The prior-year comparative inside the current filing is not used. The first XBRL year therefore has no Δ terms: they count as 0 in CbOP and score no point in the F-score.
- **197–199, staleness.** Every value comes from the latest 10-K only. A value a newer 10-K does not report is missing; it is not carried over from an older filing, so nothing outlives its own filing's 18-month limit. The v4 frames are left exactly as they were: there a value can carry over this way.
- **198, definitions.**
  - ROA is net income / year-end assets (the v4 `roa`), and asset turnover is revenue / year-end assets.
  - "Top 30% of book_to_market" means a cross-sectional percentile rank above 0.7 among eligible members that have a `book_to_market` value.
  - The F-score exists only while a fresh 10-K exists; otherwise the stock is not held.
  - The share-issuance point is 1 when the v4 `share_issuance` value is ≤ 0, and 0 when it is missing.
  - With no picks the book is 100% SPY.
- **197, 199, deciles.** These use the repository's decile book (`_book` / `quantile_weights`, as in `quality_value`): percentile rank above 0.9 among eligible members (`eligible`, 252 sessions of history) with a score. The book is in cash when fewer than 50 names have a score.
- **200 `claims_timing`:** ambiguities resolved before any backtest.
  - "The prior 52 weeks" excludes the current week, as in the Sahm rule ("its low during the previous 12 months"). So x can be negative, and the first value needs 4 + 52 weeks of data.
  - FRED serves today's vintage of `ICSA`, whose seasonal factors are revised every year. Real-time vintages (ALFRED) are not used, so a small revision look-ahead remains.
  - Releases moved by holidays are not modelled. An earlier release (the Wednesday before Thanksgiving) is used from Thursday as usual, which is conservative.
- **201 `yield_curve_timing`:** ambiguities resolved before any backtest.
  - The trigger at session *t* needs two things: the 20-session average is ≥ 0 at *t*, and it was < 0 on each of the 20 sessions before.
  - Exposure is 0.3 from the target set at the close of *t* for 252 sessions, *t* included. A new trigger inside the window restarts it.
  - The spread is aligned to the panel's sessions (2000 onward, one-session lag, gaps forward-filled at most 5 sessions). Inversions before 2000 are not seen.
- **202 `cot_timing`:** ambiguities resolved before any backtest.
  - **Contract:** CFTC contract market code `13874A`, selected by code. Its name changed from "E-MINI S&P 500 STOCK INDEX - INTERNATIONAL MONETARY MARKET" (1997-09-16 onward), to "... - CHICAGO MERCANTILE EXCHANGE" (2000-08-29), to "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE" (2022-02-08).
  - **Files:** `deacot1986_2016.zip` and `deacot{YEAR}.zip` from 2017.
  - **Percentile:** the share of the trailing 156 reports, the current one included, whose value is ≤ the current one. The full 156 reports are required, so the first signal is in 2000-10.
  - **Release dates:** the Friday after the report date, moved one business day per US federal holiday between the report date and that Friday. That is conservative: the CFTC sometimes publishes on a holiday-shortened schedule. Shutdown backlogs:
    - **2025:** the CFTC's catch-up table of 2025-12-09.
    - **2018-19:** reconstructed from press release 7864-19. The 2018-12-24 report was published 2019-02-01, then one report each Tuesday and Friday until current (2019-03-08).
    - **2013:** a conservative bound. Every report from 2013-10-01 to 2013-10-29 counts as released 2013-11-08, the date the CFTC said it would be current again.
  - **Use:** a report is usable from the first session strictly after its release date, and is forward-filled until the next.
- **203 `lunar`:** "within ±7 calendar days" compares the session's calendar date with the new moon's UTC calendar date. It applies to the session whose return is earned (the `earn_days` convention of `turn_of_month`), so a target set at close *t* is planned for the session after *t+1*.
- **204 `breadth_timing`:** "eligible members" uses the standard `eligible(panel)`: a current `sp500_pit` member with ≥ 95% of 252 sessions of history, and a defined 200-session average. So the first signal is at the end of 2000. The panel's residual survivorship bias (missing delisted names) carries into breadth.
- **205 (ambiguity resolved, before any backtest):** "needs 1260 sessions of history" is the repo's standard history test, `eligible(min_history=1260)`: a member with closes on at least 95% of the last 1260 sessions, plus closes at *t*−1260 and *t*−252. The decile book is `quantile_weights`, so a month with fewer than 50 eligible names holds nothing. On `sp500_pit` the first holding month is 2005-02.
- **206 (ambiguities resolved, before any backtest):**
  - **Volatility:** daily *log*-return volatility, at least 240 of the 252 sessions (the rule gave no minimum). The market is SPY.
  - **Ranking:** average ranks; the median rank equals the mean rank.
  - **Book:** a month needs at least 20 ranked names. Beta uses closes through *t*, and leverage is not capped.
  - **Gross bound:** the generic test asserts gross ≤ 200% for every strategy. `bab` declares `max_gross = 4.0` and the test reads that attribute, with a default of 2.0. Its gross is 1/β_L + 1/β_H and needs β_L < 0.3 to pass 4. On `sp500_pit` it averages 2.09 and peaks at 2.75.
- **207 (data availability and ambiguities, before any backtest):**
  - **Data start:** the cached Yahoo split actions start on 2007-01-03, the default start of `load_price_actions`. All 627 `sp500_pit` tickers are covered from then on, but there are no events before 2007. So the development period is 2007–2017.
  - **Small ratios:** "ratio > 1" is applied as written, which includes 81 of the 351 forward events with a ratio below 1.25. These are probably stock dividends or spin-off adjustments (not verified).
  - **Repeat splits:** a new split during the hold restarts the 252-session clock.
  - **Eligibility:** a name must stay eligible (an index member with 252 sessions of history). It is dropped if it leaves the index.
