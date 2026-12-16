# Pre-registration v10: more alternative data and published anomalies (trials 208–217)

Written 2026-12-16, before any v10 code or result, right after suite v9. The owner asked for more ideas. This suite adds ten:
- **Two calendar and macro timing rules:** the FOMC cycle, oil.
- **A robustness check of v9's only pass:** a broader R&D book.
- **Three more accounting anomalies:** gross profitability, asset growth, accruals.
- **Three EDGAR event rules:** CFO departures from 8-K text, SEC comment letters, the earnings-announcement premium.
- **One web-attention rule:** Wikipedia pageviews.

Every rule, parameter and pass criterion below is fixed now. Each strategy is backtested once on the 2018+ holdout through `configs/alpha/suite_v10.yaml`. Changes after this date go under Deviations and count as extra trials.

**Disclosure.** The 2018+ holdout has been viewed by 205 earlier trials. In v9, `rd_intensity` passed. Trial 210 (`rd_broad`) was chosen *after* that result to test whether the pass is broad, so the holdout is not independent for it. Its result can only weaken the v9 pass, never confirm it as new evidence.

## Common protocol (same as v4–v9)

- **Periods:** development 2000–2017, or from the first date the data exists; holdout 2018 onward.
- **Timing:** signal at close *t*, trade at close *t+1* (`execution_lag: 1`).
- **Costs:** 5 bps a side on `sp500_pit` and 2 bps on `spy`; borrowing shorts costs 50 bps a year. No parameter grids.
- **Point in time:** every data point is used only from the first session it was public.
  - **SEC filings:** usable from the session of acceptance if accepted before 16:00 ET on a trading day, otherwise from the next session. This is the `earnings_ear` rule. For filings with no acceptance time, the session after the filing date.
  - **10-K XBRL values:** usable from the session after the filing date and dropped after 18 months. This is the v4/v9 rule, without carrying values over from older filings, as in the v9 `accounting` frames.
  - **Daily FRED series:** one-session lag.
  - **Wikipedia daily pageviews** for day *d* (UTC): usable from session *d+1*.
- **Pass criteria (v4 rules):**
  - **Long-only stock:** holdout alpha vs `equal_weight` with Newey-West t ≥ 2.0, *and* holdout Sharpe above SPY's.
  - **SPY timing:** holdout Sharpe above SPY's *and* max drawdown no worse.
  - **Market-neutral:** holdout Sharpe ≥ 0.5 and PSR ≥ 0.95.
  - Development Deflated Sharpe < 0.5 means "promising, not established".
- **Afterwards:**
  - A pass or near-miss goes to a simulated paper account.
  - Near-miss means holdout Sharpe within 0.05 of SPY's for timing, alpha t ≥ 1.5 for long-only, or Sharpe ≥ 0.4 for market-neutral.
  - A holdout Sharpe below 0.30 is archived.
  - Nothing goes to real money on this suite alone.
- **Event books:** 5% slots, at most 20 names, SPY filler where stated. When over the cap, the newest events are kept, and ties go to the larger signal, then ticker order.
- **Hedged short event books:** each short is −5%, hedged with +5% SPY, as in v9 `restatement_short`.
- **Decile books:** these use the repository's `_book` (holds cash when fewer than 50 names have a score). "Monthly" means the first session of each month.

---

## A. Calendar and macro timing (SPY vs T-bills)

### 208 `fomc_cycle` (timing)
- **Evidence:** since 1994 the US equity premium has been earned almost entirely in even weeks of the FOMC cycle: weeks 0, 2, 4 and 6 after a scheduled meeting (Cieslak, Morse & Vissing-Jorgensen 2019, JF).
- **Data:** scheduled FOMC announcement days from the existing `fomc_days` provider. The schedule is published in advance, so this is known ahead.
- **Cycle week:** for session *t*, let *d* be the number of sessions since the most recent scheduled announcement session (the announcement day has *d* = 0). Cycle week *w* = ⌊(*d* + 1) / 5⌋, so the session before an announcement counts as week 0 of the next cycle.
- **Rule:** earn SPY's return on sessions in even weeks (*w* ∈ {0, 2, 4, 6, …}) and T-bills in odd weeks. Targets are set a session ahead (calendar known), as in `turn_of_month`.

### 209 `oil_timing` (timing)
- **Evidence:** rising oil prices predict lower stock returns the next month; investors under-react to oil news (Driesprong, Jacobsen & Maat 2008, JFE).
- **Data:** FRED `DCOILWTICO` (WTI spot, daily since 1986), one-session lag.
- **Signal:** at the first session of each month, r = the last observation of the previous calendar month divided by the last observation of the month before that, minus 1.
- **Rule:** hold 50% SPY for the month when r > 0, otherwise 100% SPY. Rebalance only when the exposure changes. Negative oil prices (April 2020) are used as reported; r is computed only when both prices are positive, else exposure is 100%.

## B. Accounting (10-K XBRL; same data and point-in-time rule as v9 section C)

### 210 `rd_broad` (long-only)
- **Purpose:** robustness of the v9 pass `rd_intensity` (see the disclosure above).
- **Score:** the same R&D / market cap as trial 199 (`rd_to_mcap` frame), among eligible members with R&D > 0.
- **Rule:** monthly; long the top **quintile**, equal weight (about twice as many names as `rd_intensity`).

### 211 `gross_profitability` (long-only)
- **Evidence:** gross profits to assets predicts returns as strongly as book-to-market (Novy-Marx 2013, JFE).
- **Score:** GP / Assets, where GP = GrossProfit, else Revenues − CostOfRevenue (the v9 fallback). Assets is from the same 10-K. GP and Assets are required, with Assets > 0.
- **Rule:** monthly; long the top decile, equal weight.

### 212 `asset_growth` (long-only)
- **Evidence:** firms that grow total assets the most underperform, and low-growth firms outperform (Cooper, Gulen & Schill 2008, JF).
- **Score:** g = Assets(latest 10-K) / Assets(previous fiscal year's 10-K) − 1. Both are required, and the previous one must be positive.
- **Rule:** monthly; long the bottom decile of g (lowest growth), equal weight.

### 213 `low_accruals` (long-only)
- **Evidence:** firms with high accruals (earnings above cash flow) underperform (Sloan 1996, TAR). The cash-flow definition follows Hribar & Collins (2002).
- **Score:** accruals = (NetIncomeLoss − NetCashProvidedByOperatingActivities) / Assets, all from the latest 10-K (v4/v9 fields). All three are required.
- **Rule:** monthly; long the bottom decile (lowest accruals), equal weight.

## C. SEC EDGAR events

### 214 `cfo_departure` (market-neutral)
- **Evidence:** CFO and CEO departures, especially abrupt ones, are followed by poor returns and operating performance (Mian 2001; Hennes, Leone & Miller 2008, for departures around restatements).
- **Data:** every 8-K / 8-K/A with item 5.02 filed by an `sp500_pit` member while it was a member. Item 5.02 was introduced in August 2004. Fetch the primary document text, using the generic User-Agent and the SEC rate limit, and cache it.
- **Event:** the text (case-insensitive, HTML stripped) contains "chief financial officer" or "principal financial officer" within 200 characters of any of these stems: "resign", "terminat", "depart", "step down", "stepping down", "will leave", "retire". It must not be an appointment-only filing. When the only stem near the CFO phrase is "retire", it counts (planned retirements stay in, as a conservative reading).
- **Rule:** short −5% for 60 sessions from the event session, hedged with +5% SPY each, at most 20 names. A new event restarts the window.

### 215 `comment_letter_short` (market-neutral)
- **Evidence:** firms that receive SEC comment letters on their filings have weaker reporting quality, and the letters' public release is informative (Dechow, Lawrence & Ryans 2016, TAR; Cassell, Dreher & Myers 2013).
- **Data:** EDGAR `UPLOAD` filings (SEC staff letters) in the cached submissions metadata. A letter becomes public on its EDGAR filing date, at least 20 business days after the review closes.
- **Rule:** short −5% for 60 sessions from the session after the `UPLOAD` filing date, hedged with +5% SPY each, at most 20 names. Several letters inside a window restart it; an event counts only while the firm is a member.

### 216 `earnings_premium` (long-only)
- **Evidence:** stocks earn a premium in the weeks they are expected to announce earnings (Frazzini & Lamont 2007; Barber, De George, Lehavy & Trueman 2013).
- **Expected date:** the prior-year release of the same quarter (8-K item 2.02, the v9 `earnings_delay` construction: the release 350–380 days earlier closest to 364 days) + 364 days. This is known in advance.
- **Rule:** hold a name from 10 sessions before its expected date until 1 session after its actual release, or until 5 sessions after the expected date if no release comes. 5% slots, at most 20 names (nearest expected dates first), SPY filler.

## D. Web attention

### 217 `wiki_attention` (long-only)
- **Evidence:** firms whose Wikipedia pageviews rise earn higher subsequent returns. The effect is attributed to attention-driven demand and is not explained by common factors (Moat et al. 2013, Sci. Rep.; Pyun 2025, SSRN; Behrendt, Peter & Zimmermann 2020).
- **Data:** the Wikimedia REST pageviews API (`per-article/en.wikipedia/all-access/user/<article>/daily`, July 2015 onward), with the generic User-Agent.
  - **Mapping:** ticker to English Wikipedia article through Wikidata. Use the item with ticker symbol `P249` on NYSE/Nasdaq (`P414`), or the item whose `P249` qualifier on `P414` matches. Fall back to the company name in `data/universes`.
  - **Redirects and renames:** follow them to today's article title. Pageviews of old titles that now redirect are not added. This is a known limitation, to be logged.
- **Signal:** a = ln(mean daily views over the last 21 days) − ln(mean daily views over the 126 days before that), using data through *t* − 1. It needs at least 100 days with data in the longer window.
- **Rule:** monthly; long the top decile of *a* among eligible members with a score, equal weight.
- **Short development period:** data starts in July 2015, and with the 147-day warm-up the development period is about 2016–2017. A pass would be "promising, not established" at best.

## E. Not in this suite (and why)

- **Reversed FINRA short volume:** v9's `short_volume` had no signal before costs (holdout Sharpe −0.27 at 0 bps). Its loss came from turnover, so reversing it would also lose.
- **Congressional trades:** the House PTR filings are scanned PDFs and the Senate site needs a session-based agreement form, so it is too heavy for this batch. The evidence is also mixed (Belmont & Sacerdote; Chen & Sacerdote 2026).
- **Intraday momentum:** free minute data (Alpaca IEX) starts in 2016, leaving no development period.

## Robustness reporting (not trials)

Following the owner's question about the 2018+ window, the report adds a calendar-year table: each strategy's return minus SPY's, by year, with the number of years it beat SPY. This shows whether a result rests on one or two years, as v9's `rd_intensity` did on 2026. It is descriptive only and changes no verdict.

---

## Deviations

- **208 (`fomc_cycle`), scheduled meetings:** `load_fomc_dates` keeps only scheduled meetings. Meetings marked "(unscheduled)", "(cancelled)" or a notation vote are dropped, and conference calls are never parsed (so the 2001 and 2008 inter-meeting cuts are absent). In 2000-2026 the dropped entries are 2020-03-02, 2020-03-15, 2020-03-18 (the cancelled scheduled March 2020 meeting) and 2025-08-22. 2020 therefore has 7 scheduled announcements, and the January-April 2020 cycle runs to week 12.
- **208 (`fomc_cycle`), session counting:** sessions are counted on the repository's NYSE holiday calendar (`event_calendar._calendar`, as `turn_of_month` and `earn_days` use), not on the panel's rows, so that targets can be planned ahead. It does not model one-off closures (2001-09-11 to 09-14, 2004-06-11, 2007-01-02, 2012-10-29/30, 2018-12-05, 2025-01-09) and counts as holidays three Dec 31 sessions when the market was open (2004, 2010, 2021). Near those dates a cycle week can be shifted by one session. An announcement date that is not a session would map to the next session; none occurs.
- **208 (`fomc_cycle`), start:** the cycle is undefined before the first announcement in the data (2000-02-02), so there is no position until then. The first target is set on 2000-01-28.
- **209 (`oil_timing`), timing:** the signal is computed at the close of the first session of each month and traded at t+1, like the other monthly rules (e.g. `vrp_timing`). The previous month's last print (usable the session after it is dated) is always known by then.
- **209 (`oil_timing`), missing data:** when r cannot be computed (a month without observations, or a non-positive price), exposure is 100%, the same as the "else" branch. In 2000-2026 only one print is non-positive (2020-04-20, -36.98), and it is not a month-end print, so the rule is never affected by it.
- **210 `rd_broad`:** the repository's `_book` holds cash when fewer than 5 / quantile names have a score, so 25 for a quintile book, not the 50 quoted in the common protocol (that figure is the decile case). The rule is "use `_book`", so the 25 stands. With real data it changes only the March–May 2010 rebalances (development period), when 25–49 eligible members had R&D > 0; the holdout is unaffected.
- **211 `gross_profitability`:** read literally, firms with neither `GrossProfit` nor both `Revenues` and `CostOfRevenue` (most banks, insurers, utilities and REITs) have no score and are not ranked. Coverage is about 57–64% of eligible member-days from 2012. No other inputs or filters were added.
- **212 `asset_growth`:** "Assets (previous fiscal year's 10-K)" is read as the v9 Δ construction (`prev_assets`). That is the point-in-time state of the fiscal year about one year (±40 days) before the latest 10-K's, as last reported by that year's 10-K or 10-K/A. It is *not* the prior-year comparative inside the latest 10-K, which v4's `asset_growth` falls back to. Latest assets must be reported, with no sign condition; previous assets must be > 0. The first XBRL 10-K has no predecessor, so the frame starts in 2011, and the book is in cash until 2011-03.
- **213 `low_accruals`:** Assets > 0 is required as the denominator (not stated; the same as every v9 ratio). The fields are the v4/v9 ones: NetIncomeLoss, else NetIncomeLossAvailableToCommonStockholdersBasic; NetCashProvidedByUsedInOperatingActivities, else its ContinuingOperations variant.
- **211–213:** "bottom decile" is built as the top decile of the negated score through `_book`. All three frames are held under the v9 rule: no carry-over from older filings, usable from the session after the filing date, dropped after 18 months.
- **214 (`cfo_departure`), distance:** "within 200 characters" is measured on the HTML-stripped text with every run of whitespace collapsed to one space; the gap between the end of one match and the start of the other is at most 200 characters, in either order. A stem must start a word ("terminat" does not match "determination"), but it may be the start of a longer word: "retire" matches "Retirement Plan", "depart" matches "department" (25 of the 1,684 fetched filings classified as departures rest on "department" alone).
- **214 (`cfo_departure`), appointment-only filings:** every item 5.02 filing carries the caption "Departure of Directors or Certain Officers; …" ("… or Principal Officers" before 2006), appointment-only ones included, so the caption's "Departure" would turn most CFO appointments into events. The caption is masked before matching; no other appointment filter is applied. Filings about compensation (a SERP "Retirement" plan, "termination" terms of a new CFO's contract) and director biographies ("retired as CFO of …") still count when the phrase and stem are close, as the literal rule says. Eye check of 40 random events: about 25 are real departures of the filer's CFO (including follow-up filings on a departure already announced), about 15 are false positives of those kinds.
- **214 (`cfo_departure`), documents and membership:** only the primary document of each 8-K is read (press-release exhibits are not). Some primary documents return HTTP 502/504 every time; for those, the same document is taken from the full submission text file (`<accession>.txt`). All 22,831 filings with item 5.02 filed during an S&P 500 stint were fetched (none failed). "While it was a member" means panel membership (which also needs a price) on the last session at or before the filing date. That leaves 22,641 filings, 7.4% of which are classified as CFO departures. The event session follows the common acceptance-time rule.
- **214 (`cfo_departure`), "department" (owner-session fix, before the run):** the stem "depart" also matched the word "department" (25 of 1,684 classified filings, for example "the finance department"). That contradicts the rule's intent (a departure), so "depart" no longer matches when followed by "ment". No other filter was added: director biographies ("retired CFO of …"), other officers and compensation text stay in as literal readings. A 40-filing spot check gave about 63% precision; noise weakens the test but does not bias it. After the fix: 1,644 events on 494 tickers.
- **215 (`comment_letter_short`):** the membership condition is checked on the event session (the session after the `UPLOAD` filing date). Acceptance times are ignored, as the rule says.
- **216 (`earnings_premium`), actual release:** the release that ends a window is the one whose prior-year release, under the v9 rule (350–380 days earlier, the closest to 364), is the release the expected date came from. A release less than 350 days after its prior-year one is not matched (866 of 52,940 releases are 330–349 days after one), so that name is held from E − 10 to E + 5 although it has already reported.
- **216 (`earnings_premium`), late releases:** "until 5 sessions after the expected date if no release comes" is read causally. A matched release after E + 5 does not extend the hold, because at E + 5 nobody knows whether one will come. A release on or before E + 5 ends the hold 1 session after it.
- **216 (`earnings_premium`), sessions:** E is the first session on or after the prior-year release + 364 days. The window runs from the 10th session before E through the exit session, both included. Expected dates beyond the panel's last date are placed on business days (this matters only for the last weeks of a panel). "Nearest expected dates first" means the smallest |sessions between t and E|; ties go to ticker order. Names are held only on sessions they are eligible members. Item 2.02 starts in August 2004, so the first windows open in 2005 and the development period is 2005–2017.
- **217 (`wiki_attention`), User-Agent:** Wikimedia refuses the repository's generic User-Agent (`data/_http.py`, contact `admin@example.org`) with HTTP 403 ("give a real contact address"). The loader sends only the generic client name `stock-research-script/1.0`, which they accept, still with no personal details. Wikimedia throttles such clients hard (HTTP 429 after about 10 requests), so the loader runs at 1 request a second and honours `Retry-After`.
- **217 (`wiki_attention`), mapping queries:** instead of per-ticker batches, two whole-exchange Wikidata queries: (1) every item with a `P414` statement on NYSE (Q13677) or Nasdaq (Q82059) carrying a `P249` qualifier, (2) every item with a direct `P249` and a `P414` on NYSE/Nasdaq; both with their English sitelink. The criteria are the pre-registered ones; it only avoids query timeouts. Tickers are normalised to the panel form (`BRK.B` → `BRK-B`). Only the 627 panel tickers with prices (the columns of `sp500_pit`, SPY excluded) are mapped.
- **217 (`wiki_attention`), name check:** `data/universes` holds company names only for today's members. Removed members' names come from the cached EDGAR submissions (current and former names of every CIK the filings cache matched to the ticker, ordered by the number of filings inside the ticker's S&P 500 stints). A Wikidata candidate is kept when its title is similar to a reference name: equal compact names (1.0), one containing the other (0.8), an acronym or a title equal to the ticker (0.6, e.g. "AMD", "ADP (company)", "FICO"), else word overlap; at least 0.3. Several candidates: the highest score wins (earlier, i.e. more primary, names first), then word overlap including legal suffixes, then a listing without an end date. An unbreakable tie, or no candidate reaching 0.3, drops the Wikidata match (4 tickers: AIV "Aimco", CCU — a reused ticker now held by a Chilean brewer —, KEY "KeyBank", ORLY "O'Reilly Auto Parts").
- **217 (`wiki_attention`), fallback:** the Wikipedia search API on the primary name, top hit only, kept only if its Wikidata item looks like a company (`P414`, `P946`, `P452` or a company class in `P31`) and its title equals a reference name in compact form. That is stricter than the Wikidata path, because the hit was not found through the ticker. 27 tickers needed it: 13 were kept, 3 rejected by the exact-name rule (FDXF → "FedEx", FITB → "Fifth Third Bank", FMCC → "Federal Home Loan Banks"), and 11 stay unmapped (AIV, CCU, CSR, EP, EPAM, FCPT, FNMA, KEY, ORLY, PODD, SLM).
- **217 (`wiki_attention`), today's mapping and titles:** the mapping (today's Wikidata) and titles (today's, after redirects) are applied to the whole history. Views of an older title that now redirects are not added, so a firm renamed after 2015 (e.g. Facebook → Meta Platforms) can show a jump in views when the title moved. Where the new title already had redirect hits on at least 100 days, the move shows up as a large score: in the real data, e.g. AMZN in October 2017 (a = 7.0, "Amazon (company)") and VTRS in December 2020. The pre-registered rule is kept; 60 of the 5,720 held name-months (1%) have a > 2. Where the redirect had few hits (META), the 100-day rule leaves the name unscored for about four months after the move. Wikipedia itself redirects some Wikidata titles to another article (DOW "Dow Inc." → "Dow Chemical Company", UAL → "United Airlines", NSC → "Norfolk Southern Railway", FHN → "First Horizon Bank", IBKR → "Interactive Brokers"); the target is used. Share classes and renamed tickers with one article (GOOG/GOOGL, NWS/NWSA, UA/UAA, FDX/FDXF, BBT/TFC) get the same score, and both can be held.
- **217 (`wiki_attention`), days and missing days:** "days" are calendar days of the daily pageview series (the data's own unit; this matches the 147-day warm-up). The API omits days with no recorded views; those are days without data and are left out of both means rather than counted as zero, consistent with "at least 100 days with data". The 21-day mean needs at least one day with data.
- **217 (`wiki_attention`), t − 1:** "data through t − 1" is the calendar day before session t, per the common rule that day d's views are usable from session d+1. A Monday session therefore uses views through Sunday. Sessions after the cache's last fetched day have no score.
