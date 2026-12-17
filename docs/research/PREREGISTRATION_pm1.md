# Pre-registration pm1: prediction markets as an asset (A) and as stock signals (B)

_Written 2026-12-16, before any contract P&L, win rate or strategy return was computed. Only data
coverage was looked at: market counts, dates, volumes, quote availability, and the shape of the
`kalshi_fed` signal (its range and gaps, to remove broken ladders). Every rule, parameter and pass
criterion below is fixed now. Later changes go under Deviations and count as extra trials._

Two experiments, kept apart from the stock suites v3–v10:

- **A. Kalshi event contracts as an asset.** Buy contracts and hold them to settlement. Kalshi
  contracts can be traded through Alpaca's Trading API (paper trading is enabled on every account).
  Its statistical power comes from thousands of contracts, not from years, so a historical test with
  a dev/holdout split by contract date is meaningful.
- **B. Kalshi odds as signals for SPY.** The odds are used as a kind of sentiment and expectations
  data. Kalshi history starts in 2021, so all of it lies inside the stock holdout (2018+), which has
  been viewed by 217 trials. **A backtest of B is exploratory only. B's verdict comes from a
  pre-registered forward paper test**: only sessions after this document is committed count.

Data: `data/kalshi.py` (loader `kalshi`) and `experiments/provider_kalshi.py` (providers `kalshi_fed`,
`kalshi_recession`). The data snapshot used for every historical number is the download of
2026-12-16.

## Data coverage (downloaded 2026-12-16)

Volumes are total contracts traded over each market's life. "Candle days" counts the daily candles
fetched (one per market per Eastern day while it was listed).

| Series | What it settles on | Markets | Events | First open → last close | Volume (contracts) | Candle days |
|---|---|---|---|---|---|---|
| KXFED | Fed funds upper bound after each FOMC meeting, "above X%" ladder | 660 | 52 | 2021-07-02 → 2028-01-26 | 62.8M | 108,158 |
| KXFEDDECISION | FOMC decision (cut / hold / hike, by size) | 200 | 40 | 2023-04-07 → 2028-01-26 | 714.1M | 30,996 |
| KXCPI | CPI month over month, "more than X%" (one decimal) | 721 | 78 | 2021-06-30 → 2027-12-10 | 29.1M | 35,686 |
| KXCPIYOY | CPI year over year, ladder | 878 | 60 | 2022-12-07 → 2027-12-10 | 41.6M | 31,308 |
| KXCPICORE | Core CPI month over month, ladder | 500 | 56 | 2022-07-01 → 2027-01-13 | 9.6M | 21,016 |
| KXGDP | Real GDP growth, advance estimate, ladder | 225 | 26 | 2021-06-30 → 2027-07-29 | 15.1M | 17,117 |
| KXPAYROLLS | Nonfarm payrolls, ladder | 441 | 46 | 2023-03-10 → 2027-01-08 | 20.2M | 38,069 |
| KXRECSSNBER | NBER recession in a calendar year | 6 | 6 | 2022-07-01 → 2028-01-31 | 11.7M | 2,070 |
| KXHIGHNY | Daily high temperature, New York | 10,126 | 1,956 | 2021-08-05 → 2026-12-18 | 160.9M | 21,759 |
| KXHIGHCHI | Daily high temperature, Chicago | ~10,165 | 1,944 | 2021-08-18 → 2026-12-18 | 118.0M | not downloaded (Deviation 1) |
| KXHIGHMIA | Daily high temperature, Miami | ~7,936 | 1,316 | 2023-05-10 → 2026-12-18 | 110.9M | not downloaded (Deviation 1) |
| KXHIGHAUS | Daily high temperature, Austin | ~7,917 | 1,313 | 2023-05-10 → 2026-12-18 | 82.5M | not downloaded (Deviation 1) |

Weather candles were still downloading when this document was first committed. The New York
counts were filled in afterwards (coverage only). Chicago, Miami and Austin were not downloaded
(Deviation 1); their market counts come from the market lists, before de-duplication.

**Quotes at the experiment-A snapshot** (defined below). This counts finalized markets with a
two-sided quote, and those with a spread of at most 5¢. Dev and holdout are split by the snapshot
candle's year (≤ 2024 / ≥ 2025). No outcome was read for this table.

| Series | Finalized | Two-sided quote | Spread ≤ 5¢ | … dev | … holdout | Median spread |
|---|---|---|---|---|---|---|
| KXFED | 435 | 39 | 38 | 25 | 13 | 1¢ |
| KXFEDDECISION | 155 | 41 | 41 | 17 | 24 | 1¢ |
| KXCPI | 543 | 304 | 265 | 177 | 88 | 3¢ |
| KXCPIYOY | 692 | 235 | 181 | 70 | 111 | 3¢ |
| KXCPICORE | 489 | 224 | 185 | 120 | 65 | 3¢ |
| KXGDP | 192 | 127 | 101 | 47 | 54 | 3¢ |
| KXPAYROLLS | 428 | 374 | 325 | 93 | 232 | 2¢ |
| KXHIGHNY | 10,114 | 7,736 | 5,117 | 2,000 | 3,117 | 4¢ |

The night before an FOMC decision most KXFED strikes are already at 0 or 1 with no two-sided quote,
hence the small counts there. Economics alone gives about 590 tradable holdout quotes, before the
favourite filter. New York weather adds about 3,100, so it is what gives PM-A1 and PM-A2 their
power.

Facts checked while building the loader:
- Old markets keep their pre-2024 tickers (`FED-22JULY-T2.25`) but are listed under today's `KX`
  series. Markets before 2023 carry no `strike_type` / `floor_strike`; the strike is read from the
  ticker.
- `expiration_value` is unreliable ("Yes", "Above 3.50%"). The rate set at a meeting is read from
  the settled ladder instead. For all 43 settled meetings from 2021-07 to 2026-12 it matches the
  FOMC target upper bound in FRED `DFEDTARU`.
- Daily candles end at midnight US/Eastern and carry the closing YES bid and ask even on days
  without trades.
- Weather market for day *D*: opens 10:00 ET on *D*−1 and closes 01:00 ET on *D*+1.
  CPI market: closes 08:29 ET on release day. KXFED: closes five minutes before the 14:00 ET
  statement.
- Fees (from `/series`): every series above is `quadratic` with multiplier 1, except KXFED,
  KXFEDDECISION, KXCPI, KXCPIYOY, KXGDP and KXPAYROLLS, which are `quadratic_with_maker_fees`.

## Costs (both experiments)

- **Kalshi trading fee** per order of *C* contracts at price *P* (dollars) is
  ceil-to-the-cent(coef × multiplier × *C* × *P* × (1 − *P*)). Takers pay coef 0.07. Makers pay 0.0175,
  and only on `quadratic_with_maker_fees` series. There is no fee at settlement. Sources: Kalshi's fee
  schedule (the formula as in its CFTC rule filing and in Bürgi, Deng & Whelan), with the per-series
  fee type from the API.
- **Alpaca** charges $0.02 per contract per side ($0.01 Kalshi + $0.01 Alpaca, "additional fees may
  apply").
- **Pre-registered cost per contract** = max(Kalshi fee on a 100-contract order / 100, $0.02),
  paid once at entry (`data.kalshi.fee_per_contract`). Holding to settlement means no exit fee. The
  current fee schedule is applied to every year (makers paid no fee before April 2025, so this is
  conservative).
- **Stocks (B):** 2 bps a side on SPY. Cash earns the T-bill rate. Same engine as v4–v10.

---

## Experiment A: Kalshi contracts as an asset (trials PM-A1 to PM-A3)

**Evidence.**
- Bürgi, Deng & Whelan (2025/2026) studied 313,972 contract prices on Kalshi, 2021 to April 2025:
  - The average pre-fee return is −20%.
  - Takers lose 31.5% on average and makers 9.6%.
  - Contracts at 10¢ and below lose over 60%. Contracts above 70¢ earn small but statistically
    significant positive returns after fees. Makers who buy at 50¢ or more earn 2.6% on average.
  - The bias is significant in every year 2021–2025 and in most categories, including financials,
    climate/weather and economics (not significant in politics or entertainment). It is shrinking
    over time.
- The favourite–longshot bias is old and robust in betting markets. Snowberg & Wolfers (2010)
  attribute it to probability misperception.
- Diercks, Katz & Wright (2026, FEDS 2026-010) find Kalshi's macro forecasts about as accurate as
  consensus surveys, and better on headline CPI. A free public nowcast is therefore unlikely to beat
  Kalshi often; only large gaps are traded (PM-A3).

### Common protocol (A)

- **Universe:** every market of KXFED, KXFEDDECISION, KXCPI, KXCPIYOY, KXCPICORE, KXGDP,
  KXPAYROLLS, KXHIGHNY, KXHIGHCHI, KXHIGHMIA and KXHIGHAUS (weather is New York only, per
  Deviation 1). It must have `result` yes or no and a
  settlement value of 0 or 1. Voided and fractional markets are dropped and their number reported.
- **Snapshot:** the last daily candle that ends at least 6 hours before the market's `close_time`.
  This is the midnight before the measured day for weather, the midnight before release day for
  CPI / jobs / GDP, and the midnight before decision day for the Fed. Quotes: *b* = closing YES bid
  and *a* = closing YES ask of that candle. The NO ask is 1 − *b* and the NO bid is 1 − *a*.
- **Tradable quote:** 0 < *b* ≤ *a* < 1 and *a* − *b* ≤ 0.05.
- **Return per contract**, on the dollars put in: r = (payout − price − fee) / (price + fee), where
  payout is 1 if the side bought wins and 0 otherwise.
- **Sizing:** one contract per qualifying market, so roughly equal dollars per contract (prices
  are 0.70–0.95 in A1/A2). Statistic: mean r.
- **Clusters:** the Eastern calendar date of `close_time`. All contracts that settle on one day
  (several cities, several strikes of one event) form one cluster.
- **Periods** (by close date):
  - **dev:** 2021-07-01 → 2024-12-31;
  - **holdout:** 2025-01-01 → 2026-12-15;
  - **forward:** close dates after this document's commit.

  The paper's sample overlaps the first four holdout months (to April 2025). That is the
  literature, not our own look, and is disclosed here.
- **Run once:** each rule is computed once on dev and holdout together, after this document is
  committed.

### PM-A1 `pm_fav_taker`: buy the favourite at the ask
- **Signal:** at the snapshot, the side (YES or NO) whose ask is in [0.70, 0.95].
- **Entry:** buy one contract of that side at its ask (taker). The fee is the taker fee per the
  cost rule.
- **Exit:** hold to settlement.
- **Why 0.70–0.95:**
  - 0.70 is where the paper's post-fee returns turn significantly positive.
  - Above 0.95, the $0.02 fee is more than 2% of the price and the upside is at most 5¢.

### PM-A2 `pm_fav_maker`: bid for the favourite
- **Signal:** at the snapshot, the side whose bid (YES: *b*; NO: 1 − *a*) is in [0.70, 0.95].
- **Entry:** a limit buy of one contract at that bid. It counts as filled only if the **next**
  daily candle (still before close) shows a trade strictly through the limit:
  - for a YES limit *L*: YES trade-price low < *L*;
  - for a NO limit *L*: YES trade-price high > 1 − *L*.

  Otherwise there is no trade. This ignores queue priority and is conservative on fill count. The
  candle includes the measured day for weather, so adverse selection is in the test. The fee is the
  maker fee per the cost rule (so at least $0.02).
- **Exit:** hold to settlement.
- **Caveat:** Alpaca's paper simulator fills limit orders only against the displayed quote, so a
  forward paper test of A2 cannot measure maker fills. A2 can reach PROMISING at most until a
  maker-capable route exists.

### PM-A3 `pm_cpi_nowcast`: CPI ladders against the Cleveland Fed nowcast
- **Markets:** KXCPI (headline CPI month over month, "more than *x*%" at one decimal) and KXCPICORE
  (core CPI month over month, "Will CPI Core rise more than *x*%"; the same structure). If
  KXCPICORE's full rules turn out to differ (for example in rounding), the difference is logged as a
  deviation before the run.
- **Nowcast:** the Cleveland Fed inflation nowcast for the target month. Its daily history per target
  month is in the site's `nowcast_month.json`: 162 target months, 2013-07 on. μ is the latest nowcast
  dated on or before the snapshot candle's day (nowcasts are published in the morning, so they come
  before that candle's midnight close).
- **Uncertainty:** σ (headline) and σ (core) are the RMSE of the last nowcast before each release
  against the actual month-over-month change rounded to one decimal, for target months 2013-07 →
  2020-12. That window is before any Kalshi data.
  - Actuals come from FRED CPIAUCSL / CPILFESL (current vintage).
  - Seasonal-factor revisions make these differ slightly from the first print Kalshi settles on.
    This affects only σ and is a known limitation.
- **Model probability:** p = P(rounded change > *x*) = 1 − Φ((*x* + 0.05 − μ) / σ).
- **Rule:**
  - buy YES at *a* when p − (*a* + fee) ≥ 0.05;
  - buy NO at 1 − *b* when (1 − p) − (1 − *b* + fee) ≥ 0.05.

  Taker, one contract per qualifying market, held to settlement. The same tradable-quote filter
  applies.

### Pass criteria (A)

Each rule gets a contract scorecard on the holdout:

| # | Check | Rule |
|---|---|---|
| 1 | holdout | mean r > 0 and one-sided cluster-bootstrap p < 0.05 / 3 = 0.0167 (Bonferroni over PM-A1..A3) |
| 2 | dev | mean r > 0 in dev |
| 3 | consistent | mean r > 0 in ≥ 60% of the holdout calendar quarters that have ≥ 20 contracts (A3: ≥ 3) |
| 4 | not_one_part | holdout mean r > 0 without its single best calendar month (by P&L), and (A1, A2) without its best series |
| 5 | recent | mean r > 0 over the last 6 holdout months (closes 2026-06-16 → 2026-12-15) |
| 6 | costs | holdout mean r > 0 with 1¢ per contract added to the price (one tick of slippage) |

- **Bootstrap:** 10,000 resamples of close-date clusters with replacement (seed 0). p is the share
  of resampled means ≤ 0. Also reported for each rule and period:
  - N, the number of clusters, and the hit rate (share of contracts that win) against the
    break-even hit rate (mean price + fee);
  - mean price, mean fee and P&L per contract;
  - the cluster-robust t-statistic.
- **Minimum sample:** the holdout needs ≥ 300 contracts and ≥ 50 clusters (A3: ≥ 50 contracts and
  ≥ 15 releases). Below that the verdict is INSUFFICIENT. Such a rule may go to a forward paper test
  only if its dev mean r > 0.
- **Tiers:**
  - **WINNER:** checks 1–6 all pass.
  - **PROMISING:** holdout mean r > 0 with unadjusted p < 0.05, check 6 passes, and ≥ 4 of 6.
  - **FAIL:** anything else.
- **Why "costs" is one tick and not 3× costs as for stocks:** the edge the paper documents for
  favourites is 2–3% of price, about 2¢. Three times a 2¢ fee would require an edge no favourite
  strategy can have by construction. One tick is the realistic slippage when hitting the ask.
- **Afterwards:**
  - WINNER and PROMISING rules run on an Alpaca paper account; forward contracts only.
  - Forward verdict after ≥ 200 contracts and ≥ 6 months: mean r > 0 with bootstrap p < 0.05.
  - Real money only for a WINNER that also passes forward, with the owner's approval.
- **Trial count (A):** a family of 3 (PM-A1..A3). Any rule added later raises the Bonferroni
  divisor for every later verdict. A trials are not stock trials and do not enter the stock DSR.

---

## Experiment B: Kalshi odds as signals for SPY (trials 218–220)

Stock trials, numbered after suite v10 (208–217). The stock trial total becomes 220, and the
Deflated Sharpe for these rules uses 220 trials.

### Common protocol (B)

- **Universe and engine:** universe `spy`; each rule holds SPY and T-bills. `execution_lag: 1`,
  2 bps a side.
- **Point in time:** a Kalshi daily candle for Eastern day *d* is usable from the close of the first
  session strictly after *d* (`provider_kalshi.align_daily`). It is traded one session later.
  - **Implied probability:** the mid of the closing bid and ask, only when the spread is ≤ 10¢.
    A market's mid is carried at most 3 days.
  - **Ladders:** made monotone by isotonic regression.
  - **Expected values:** need a complete ladder (≤ 0.10 of the probability mass below, above, or in
    a gap).
  - **Fed target:** known only once the last closed meeting has settled.
- **Missing signal:** the rule's neutral position (stated per rule).
- **Exploratory backtest:**
  - **Period E:** from each rule's first usable signal to 2026-12-16.
  - Computed once, after this document is committed, and reported as exploratory.
  - It can only move a rule's verdict through checks 2, 3, 8 and 9 below. It is never a pass on its
    own.
- **Forward test:**
  - **Period F:** sessions from 2026-12-17 (the first session after this commit) on.
  - Signals and targets are logged daily by the research loop (a shadow account). Implementing that
    logger is phase 2.
  - **Verdict** at 504 forward sessions (about 2028-12). An interim report at 252 sessions is
    descriptive only. No early promotion; a rule may be archived early only if the owner decides.

### 218 `fed_path_timing` (timing)
- **Evidence:**
  - Neuhierl & Weber (2019, JME) find that weekly changes in the slope of the expected policy path
    (from fed funds futures) predict stock returns: a more expansionary path is followed by higher
    returns.
  - Moench & Stein (2019, JME comment) find the predictability confined to 1999–2001. The prior is
    therefore weak.
  - Kalshi's KXFED ladders give the same expected path, with a full distribution.
- **Signal:** `rev3_bp` from `kalshi_fed` is the change over the last 7 calendar days of the
  expected fed funds upper bound after the **third** upcoming meeting (about 4–6 months ahead). It is
  measured for that same meeting, so a meeting roll is never read as a revision.
- **Rule:** at the first session of each week:
  - if `rev3_bp` > 0 (a hawkish revision), hold 50% SPY and 50% T-bills for the week;
  - otherwise, or when the signal is missing, hold 100% SPY.

  Trade only when the exposure changes.
- **Coverage:** `rev3_bp` is defined on 52% of calendar days from 2022 on (by year: 37%, 46%, 49%,
  87%, 39%). 2022's far-meeting
  ladders often did not list strikes high enough, and quote gaps break completeness. On the
  remaining days the rule holds SPY.

### 219 `announcement_uncertainty` (timing)
- **Evidence:**
  - Stock returns and Sharpe ratios are much higher on days with scheduled CPI, employment and FOMC
    announcements: 11.4 bp against 1.1 bp a day, 1958–2009 (Savor & Wilson 2013, JFQA).
  - Ai & Bansal (2018, Econometrica) explain this premium as compensation for the uncertainty that
    the announcement resolves. So the premium should be larger when more uncertainty is resolved.
  - Kalshi ladders measure that uncertainty directly.
- **Announcement sessions:** the Eastern date of `close_time` of each event in KXCPI (CPI release),
  KXPAYROLLS (jobs report) and KXFED (FOMC statement), mapped to the session on that date. The dates
  are scheduled in advance.
- **Uncertainty:** *u* = the standard deviation of the event's ladder distribution, read from the
  provider value at the session **two** sessions before the announcement session *A* (so the target
  for *A* is set at the close of *A*−2 and traded at the close of *A*−1, as calendar rules do).
  - Mass between two adjacent strikes sits at their midpoint.
  - Mass below the lowest strike sits half a median spacing below it; mass above the highest
    sits half a spacing above it.
  - An incomplete ladder means *u* is missing.
- **Rule:**
  - On *A*, hold 100% SPY when *u* is above the median *u* of the previous 12 announcements of the
    same type that had a *u*.
  - On every other session, and when *u* or its 12 predecessors are missing, hold T-bills.
  - Several announcements on one session: hold SPY if any qualifies.
- **Note:** SPY is held about 15–20 sessions a year. The timing rule (Sharpe above SPY's,
  drawdown no worse) still applies. Forward power will be low (about 30 qualifying sessions in two
  years), and this is said up front.

### 220 `recession_odds_timing` (timing)
- **Evidence:** this tests whether the crowd's recession probability carries more than the term
  spread did. Trial 201 (`yield_curve_timing`, a near-miss in v9) used the curve as a recession
  signal. Recession-risk timing is the weakest-grounded rule here.
- **Signal:** `p_recession` from `kalshi_recession`, the implied probability of the KXRECSSNBER
  market for the current calendar year, at the first session of each month.
  - The year is the one in the market's ticker (`RECSSNBER-23` is about 2023). These markets close
    the following January, after NBER's dating, so the close year is not used.
  - The current-year market switches each January. The 2022 market closed on 2022-07-28 and no
    market covers the rest of 2022. The signal therefore starts in practice on 2023-01-02, and
    covers 97% of days since.
  - The market's resolution depends on NBER's dating, which comes with a long lag. The probability
    is still a real-time crowd estimate.
- **Rule:** hold 50% SPY and 50% T-bills for the month when `p_recession` ≥ 0.50; otherwise, or
  when it is missing, hold 100% SPY.

### Pass criteria (B): the v11 nine-check scorecard, mapped to a forward test

Same checks and tiers as [PASS_STANDARD.md](PASS_STANDARD.md). The holdout's role is played by the
forward period F, and development's role by the exploratory period E:

| # | v11 check | pm1 version (timing rules, excess returns over T-bills) |
|---|---|---|
| 1 | holdout_rule | F: Sharpe > SPY's **and** max drawdown no worse than SPY's |
| 2 | dev | E: Sharpe ≥ SPY's |
| 3 | consistent | rolling 126-session windows over E ∪ F: Sharpe ≥ SPY's in ≥ 60% |
| 4 | not_one_year | F: Sharpe ≥ SPY's with its best calendar quarter against SPY removed |
| 5 | recent | the last 126 sessions of F: Sharpe ≥ SPY's |
| 6 | ex_crash | F without SPY's worst 20-session window (if SPY fell more than 10% in it; otherwise F unchanged): Sharpe ≥ SPY's |
| 7 | costs | break-even cost ≥ 3× the assumed 2 bps |
| 8 | factors | Fama-French-6 alpha t ≥ 2 over E ∪ F |
| 9 | luck | Deflated Sharpe ≥ 0.95 over E ∪ F with 220 trials |

- **WINNER:** checks 1–7 all pass and at least one of 8 and 9.
- **PROMISING:** checks 1 and 7 pass and ≥ 7 of 9 in total.
- **FAIL:** anything else.
- A check that cannot be computed counts as failed.
- Quarters and 126-session windows replace years and 3-year windows because F is two years long.
  Nothing else is relaxed.
- WINNER means a paper account at once and real money only after the go-live gate, as in v11.
  PROMISING means a shadow account only.

---

## Excluded ideas (and why)

- **Election and partisan sector tilts** (Snowberg, Wolfers & Zitzewitz 2007): Kalshi has one
  presidential election (2024) and one midterm (2026). One or two events give no power, and the next
  test would be 2028.
- **Tariff and policy odds:** more than 100 Politics series. They are mostly one-off questions
  from 2025 on, with no continuous index. Building one would mean hand-picking markets after seeing
  them.
- **Earnings-call mention markets:** these start in 2025-03, with 6–16 calls per company (AAPL:
  143 markets over 10 calls; TSLA: 170 over 16; GS: 91 over 6; MCD: 103 over 7). They price words,
  not fundamentals. Too little history.
- **GDP against GDPNow (as A):** KXGDP has 26 events in total, about 8 in the holdout, below any
  useful minimum.
- **Weather against NWS forecasts (as A):** the NWS API serves only current forecasts. Archived
  forecasts as issued (NDFD at NCEI) are bulk GRIB files. This could become a forward-only test
  later.
- **Payrolls against consensus; Fed odds against fed funds futures:** neither consensus history nor
  futures history is free.
- **S&P 500 range and above/below markets (KXINX\*, about 870k markets) as stock signals:** an
  implied distribution of SPY itself, like options and VIX. That is redundant, and the data is huge.
- **Recession contracts as an asset:** 6 markets.
- **KXFEDDECISION as a separate signal:** the same information as KXFED, with a shorter history
  (2023+). It is used only in A's universe.
- **Pre-FOMC drift conditioned on Kalshi odds** (Lucca & Moench 2015): too close to v10's
  `fomc_cycle` (trial 208) to be a separate idea.
- **Polymarket:** its API host does not resolve from this machine (DNS refused).

## Sources

- Bürgi, Deng & Whelan, "Makers and Takers: The Economics of the Kalshi Prediction Market":
  - CESifo WP 12122: https://www.ifo.de/en/cesifo/publications/2025/working-paper/makers-and-takers-economics-kalshi-prediction-market
  - UCD WP2025_19: https://www.ucd.ie/economics/t4media/WP2025_19.pdf
  - full text: https://www.karlwhelan.com/Papers/Kalshi.pdf
- Diercks, Katz & Wright (2026), "Kalshi and the Rise of Macro Markets", FEDS 2026-010:
  https://www.federalreserve.gov/econres/feds/files/2026010pap.pdf
- Snowberg & Wolfers (2010), JPE 118(4): https://www.nber.org/papers/w15923
- Snowberg, Wolfers & Zitzewitz (2007), QJE, "Partisan Impacts on the Economy: Evidence from
  Prediction Markets and Close Elections".
- Wolfers & Zitzewitz (2004), JEP, "Prediction Markets".
- Neuhierl & Weber (2019), JME 108: https://econpapers.repec.org/RePEc:eee:moneco:v:108:y:2019:i:c:p:140-155
  - Moench & Stein's comment: https://econpapers.repec.org/RePEc:eee:moneco:v:108:y:2019:i:c:p:156-161
- Savor & Wilson (2013), JFQA 48(2): https://ideas.repec.org/a/cup/jfinqa/v48y2013i02p343-375_00.html
- Ai & Bansal (2018), Econometrica 86(4): https://www.econometricsociety.org/publications/econometrica/2018/07/01/Risk-Preferences-and-the-Macroeconomic-Announcement-Premium
- Cleveland Fed inflation nowcasting: https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting
  - Knotek & Zaman, WP 14-03: https://www.clevelandfed.org/publications/working-paper/wp-1403-nowcasting-us-headline-and-core-inflation
- Kalshi API documentation:
  - historical data: https://docs.kalshi.com/getting_started/historical_data
  - rate limits: https://docs.kalshi.com/getting_started/rate_limits
  - candlesticks: https://docs.kalshi.com/api-reference/market/get-market-candlesticks
  - fee rounding: https://docs.kalshi.com/getting_started/fee_rounding.md
  - fee schedule: https://kalshi.com/docs/kalshi-fee-schedule.pdf
- Alpaca prediction markets:
  - https://docs.alpaca.markets/us/docs/prediction-markets
  - FAQ (fees): https://docs.alpaca.markets/us/docs/prediction-markets-faqs

## Deviations

1. **Weather restricted to New York (KXHIGHNY), 2026-12-16.**
   - **Decision:** the owner's, made before any P&L was computed. The reason is download time,
     about 1 hour per city at a polite request rate. Other cities can be added later as separately
     counted trials.
   - **What changes:** PM-A1 and PM-A2 use KXHIGHNY as their only weather series. KXHIGHCHI,
     KXHIGHMIA and KXHIGHAUS are dropped from the experiment-A universe. Everything else is
     unchanged: the economics series, snapshot, price bands, fees, periods and pass criteria.
   - **Trial count:** unchanged. The plan counted the weather cities as part of one pooled universe
     per rule, not as separate trials, so experiment A is still PM-A1..A3 and the Bonferroni divisor
     is still 3. Adding a city later re-runs PM-A1 / PM-A2 on a different universe. That counts as a
     new trial (PM-A4, ...) and raises the divisor for every verdict after it.
   - **Expected effect:** fewer contracts, which makes an INSUFFICIENT verdict (below the
     300-contract / 50-cluster minimum) more likely for PM-A2. The minimum is not lowered.
