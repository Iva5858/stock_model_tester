# Pre-registration: strategy suite v4

**Written 2026-12-16, before any v4 strategy was coded or run.** Every rule, parameter and pass criterion below is fixed. Changes after results are seen must be logged in the "Deviations" section at the bottom, with the reason, and count as extra trials.

## Why pre-register

Suite v3 tested 21 strategies (156 configurations including grids) and viewed the 2018–2026 holdout once. None beat SPY. The v4 ideas below have **not** been run on any period. Fixing their rules first means the 2018–2026 holdout is still out of sample *for these ideas*, and the multiple-testing bar counts the v3 trials too (`prior_suites: [suite_v3_main]`).

## Common protocol (unchanged from v3)

- Development period: start of data → 2017-12-31. Holdout: 2018-01-01 → 2026-12-15.
- Execution lag 1 day; costs 5 bps one-way on stocks, 2 bps on SPY/ETFs; borrow 50 bps/yr; leverage at T-bill + 100 bps; cash earns the 13-week T-bill.
- S&P 500 universe with "date added" membership (survivorship caveat as in v3).
- **No parameter grids in v4.** Each idea runs at the single setting below.
- During development, code may be debugged **on the development period only**. Holdout statistics are produced once, by the final `alpha sweep`.
- All outside data is used **point-in-time**: an event or filing is usable only from the first close *after* it became public (SEC acceptance timestamp, or ex-date for dividends).

## Hypotheses and fixed rules

| # | Config label | Rule (fixed) | Data | Expected sign / mechanism |
|---|---|---|---|---|
| 1 | `insider_cluster` | Monthly. Stocks where ≥ 1 **opportunistic** insider (officer or director) made an open-market purchase (Form 4 code `P`) with filing date in the previous 3 calendar months. "Routine" insiders are those who bought in the same calendar month in each of the 3 prior years (Cohen, Malloy & Pomorski 2012); they are excluded. Equal weight, each name ≤ 10%; if fewer than 10 names, the unfilled weight is held in SPY. | SEC Form 3/4/5 insider data sets (2006+) | + : insiders buy on private information |
| 2a | `earnings_drift` | For each 8-K with item 2.02 (results of operations), the event day d0 is the first session whose close reflects the filing (acceptance before 16:00 ET → that day, else next session). Earnings-announcement return EAR = stock minus SPY return, cumulative over d0−1 … d0+1. Known at close d0+1. Long if EAR is above the 80th percentile of all EARs in the trailing 252 sessions; hold 60 sessions. Equal weight across held names. | SEC EDGAR submissions (8-K item 2.02, 2004+) | + : post-earnings drift; market under-reacts (Brandt et al. 2008) |
| 2b | `earnings_drift_ls` | As 2a, plus short names below the 20th percentile; dollar neutral (0.5 / 0.5). | same | + |
| 3a | `ml_ranker_fund` | The v3 `ml_ranker` (same model, features, refit schedule) plus point-in-time fundamental features: gross profitability (gross profit / assets), ROA, accruals ((net income − operating cash flow) / assets), asset growth (yoy), share issuance (yoy change in shares outstanding), book-to-market, earnings yield, sales growth (yoy). Values come from the latest 10-K, usable from the first close after its filing date. Long top decile. | SEC XBRL company facts (2009+) | + : fundamentals add information that prices lack (Gu, Kelly & Xiu 2020) |
| 3b | `quality_value` | No ML: average cross-sectional rank of gross profitability, book-to-market, −asset growth and −share issuance; long top decile, monthly. | same | + : profitability and value premia (Novy-Marx 2013; Fama & French 2015) |
| 5a | `dividend_month` | Monthly, the book held exactly over each calendar month. Long stocks predicted to go ex-dividend this month (an ex-dividend 3, 6, 9 or 12 months earlier, in the same month offset). Equal weight. | yfinance dividend history | + : dividend-month premium (Hartzmark & Solomon 2013) |
| 5b | `dividend_month_ls` | Long the predicted payers above, short the dividend payers *not* predicted to pay this month; dollar neutral. | same | + |
| 9 | `fomc_drift` | Hold SPY only on scheduled FOMC announcement days (close d−1 → close d); T-bills otherwise. | Federal Reserve meeting calendars | + : pre-FOMC drift (Lucca & Moench 2015) |
| 10a | `seasonality` | Monthly, the book held exactly over each calendar month. Score = average return of the stock in the same calendar month over the previous 20 years (at least 5 years required). Long top decile, equal weight. | prices | + : return seasonality (Heston & Sadka 2008) |
| 10b | `seasonality_ls` | As 10a, short bottom decile; dollar neutral. | prices | + |
| 16 | `vix_term` | Daily. SPY exposure 1.0 when the 5-day average of VIX/VIX3M is below 1.0 (contango), else 0 (T-bills). | ^VIX, ^VIX3M (2007-12+) | + : backwardation flags high-risk regimes; exit before the worst days |
| 18a | `panic_buyer` | SPY at 1.0 normally; 1.5 (levered, financing cost applies) for 63 sessions after a **panic day**: SPY ≥ 15% below its 252-day high and VIX ≥ 30. A new panic day restarts the 63-session window. | prices, ^VIX | + : buying forced selling; recoveries were V-shaped |
| 18b | `trend_vol_panic` | v3 `trend_vol`, except exposure is forced to at least 1.0 during the same 63-session panic windows. | same | + : fixes trend_vol's sell-at-the-bottom weakness |

13 configurations. Total trials for the Deflated Sharpe Ratio: 156 (v3) + 13 = **169**.

## Pass criteria (decided now)

A strategy **passes** only if all of its criteria hold on the **holdout**:

- **Long-only stock strategies** (1, 2a, 3a, 3b, 5a, 10a): annualised alpha against **equal_weight** (the survivorship-bias proxy) with Newey-West t ≥ 2.0, **and** net Sharpe above SPY's.
- **Market-neutral** (2b, 5b, 10b): net Sharpe ≥ 0.5 and Probabilistic Sharpe Ratio ≥ 0.95.
- **SPY timing** (9, 16, 18a, 18b): net Sharpe above SPY's **and** max drawdown no worse than SPY's.

A strategy that passes on the holdout but has a development-period Deflated Sharpe Ratio below 0.5 is reported as **"promising, not established"**. Only a strategy that passes and has DSR ≥ 0.5 is called **"established"**. Either way the next step is forward paper trading, not real money.

## Deviations

Clarifications made while implementing, before any holdout result was produced. None changes a rule's intent.

1. **`insider_cluster`, routine rule:** an insider is routine for a purchase in year *y* if they bought the same issuer's stock in one and the same calendar month in each of *y−1, y−2, y−3* (the Cohen, Malloy & Pomorski definition), using only history filed before the current filing. Routine history counts purchases from Forms 4, 4/A and 5; the signal counts original Form 4 filings only.
2. **`insider_cluster`, data start:** the SEC data sets begin in 2006, so nobody can be classified routine before 2009. In 2006–2008 every officer/director buyer counts as opportunistic. The strategy holds only SPY before the first signal (April 2006).
3. **`insider_cluster`, timing:** the data sets give a filing date but no acceptance time, so a filing counts from the first session after its filing date. The engine's 1-day lag comes on top, which is conservative.
4. **`insider_cluster`, joint filings:** a filing with several reporting owners credits each officer/director owner.
5. **`earnings_drift(_ls)`, timing:** SEC acceptance timestamps are UTC; they are converted to America/New_York before the 16:00 rule is applied.
6. **`earnings_drift(_ls)`, open choices:** 8-K/A amendments filed more than 5 sessions after the original count as new events (≤ 307 filings, as the rule literally reads). There is no minimum number of EARs before the trailing percentile is used. A new qualifying event on a held name restarts its 60-session hold, and its side can flip in the long-short version. A name that stops being eligible leaves the book. EARs exactly at a percentile do not enter.
7. **`earnings_drift(_ls)`, coverage:** ticker→CIK uses today's SEC mapping, so companies whose CIK changed have thinner early-year history (adds to the snapshot universe's survivorship bias).
8. **`ml_ranker_fund` / `quality_value`, data start:** XBRL company facts begin 2009–2011 (coverage 68% of eligible names in 2010, 95% in 2011, ~99% after). Before that the fundamental features are NaN; `ml_scores` treats NaN as 0 and trains across both regimes, as specified. `quality_value` holds no fundamental book before coverage exists.
9. **Fundamentals, timing:** a 10-K value is usable from the first session strictly after its filing date, then the engine's 1-day lag applies; values older than 18 months are dropped. Amendments override only the fields they report, and a late amendment for an older year never replaces a newer report.
10. **Fundamentals, data-quality floors (set without looking at returns):** share counts under 1M are treated as missing (placeholder values), and market-cap-based ratios are dropped when market cap is outside $100M–$10T. Multi-class share counts are summed and priced at the traded class, so some multi-class firms (e.g. BRK) are mostly missing.
11. **Fundamentals, predecessor filers:** where SEC's ticker map points at a post-reorganization registrant, the verified predecessor CIK is used before the new registrant's first 10-K (XOM, GOOGL/GOOG, DIS, CI, BLK, APA, MDT, ETN, ICE, AVGO, VTRS, STE). Ambiguous merger cases (DD, BKR, EVRG, LIN, ...) start later.
12. **`quality_value`, breadth:** gross profitability needs cost of revenue, which financials, utilities, REITs, most energy names and many service firms do not report, so only ~165 names have all four inputs and the top decile holds ~16 stocks.
13. **`panic_buyer` (18a) and `trend_vol_panic` (18b) are holdout-informed.** Their motivation ("recoveries were V-shaped"; "fixes trend_vol's sell-at-the-bottom weakness") came from looking at the v3 holdout crashes of 2020 and 2025, which are inside the 2018+ holdout. A holdout pass for them is therefore not out-of-sample evidence. They are judged on the development period and on forward paper trading only; their holdout numbers are reported but marked as informed. (Logged before the v4 sweep was run, after an independent review flagged it.)
14. **Universe and engine fixes before the v4 run (not result-driven):** the primary universe becomes `sp500_pit` (point-in-time S&P 500 membership since 1996, including removed names where free prices exist), with `sp500` kept for comparison. The engine now books price gaps when prices return and charges a −30% delisting return when a held name's data ends early. These changes were made because of an independent code review and the survivorship measurement, without looking at any v4 result.
