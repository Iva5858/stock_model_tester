# Idea backlog

A living list of strategy ideas for the research loop. Each row gives:
- the claim and the paper behind it;
- the data it needs (free and scrapable unless marked);
- its status.

An idea becomes a trial only when it is pre-registered in a `PREREGISTRATION_vN.md` and run once through the suite sweep. Last updated 2026-12-16, after suite v9 (205 backtested trials; one fragile pass, `rd_intensity`).

## What 205 trials taught us (read before adding ideas)

- **Price-only daily anomalies on large US stocks are arbitraged away.** Momentum, reversal, low-vol, 52-week high, seasonality, overnight, lottery and lead-lag all failed or decayed on the 2018+ holdout. McLean & Pontiff (2016) and Chen & Zimmermann (2022) say the same: post-publication returns roughly halve, and halve again once microcaps are removed.
- **SPY timing rules mostly trade drawdown for Sharpe.** The near-misses (`credit_timing`, `corr_timing`, `trend_vol_panic`) cut drawdowns but match SPY's Sharpe at best.
- **The best remaining odds are in data with frictions:** data that is costly to collect, clean or interpret. That means filings metadata, short-sale flow, deeper accounting, and text read by an LLM in real time. Simple and popular claims (the moon, Halloween, opex) are cheap to test, and a failure is worth publishing.
- **Costs kill high-turnover ideas.** Always look at the break-even cost: `size_lead_lag` traded 84× a year and broke even at 23 bps.

## Suite v9 (run once on 2026-12-16; results in [RESULTS_v9.md](RESULTS_v9.md) and [FINDINGS §12](FINDINGS.md))

Outcome:
- **Pass (fragile):** `rd_intensity`.
- **Near-misses:** `yield_curve_timing` and `breadth_timing`, so the three of them are paper-traded.
- **Archived:** `restatement_short`, `late_filer_short`, `earnings_delay`, `filing_size_change`, `short_volume`, `piotroski` and `bab`.
- **Failed but kept:** the rest.

| Trial | Strategy | Idea | Data |
|---|---|---|---|
| 192 | `restatement_short` | Short after 8-K item 4.02 non-reliance restatements (Palmrose et al. 2004) | EDGAR submissions |
| 193 | `late_filer_short` | Short after NT 10-K / NT 10-Q late-filing notices (Bartov & Konchitchki 2017) | EDGAR submissions |
| 194 | `earnings_delay` | Late reporters short, early reporters long (Johnson & So 2018) | EDGAR 8-K 2.02 timing |
| 195 | `filing_size_change` | "Lazy prices" proxy: big year-over-year 10-K size changes underperform (Cohen, Malloy & Nguyen 2020) | EDGAR filing sizes |
| 196 | `short_volume` | Abnormal off-exchange short-sale ratio predicts low returns (Diether, Lee & Werner 2009) | FINRA Reg SHO daily files, scraped from 2009 |
| 197 | `cash_profitability` | Cash-based operating profitability (Ball et al. 2016) | XBRL company facts |
| 198 | `piotroski` | F-score ≥ 8 among cheap stocks (Piotroski 2000) | XBRL |
| 199 | `rd_intensity` | High R&D to market cap (Chan, Lakonishok & Sougiannis 2001) | XBRL |
| 200 | `claims_timing` | Rising jobless claims → de-risk (a claims version of the Sahm rule) | FRED ICSA |
| 201 | `yield_curve_timing` | De-risk for a year after the curve un-inverts (Estrella & Mishkin 1998) | FRED T10Y3M |
| 202 | `cot_timing` | Speculator positioning in S&P futures (Wang 2003) | CFTC COT, scraped |
| 203 | `lunar` | New-moon vs full-moon returns (Yuan, Zheng & Zhu 2006) | computed |
| 204 | `breadth_timing` | Share of members above their 200-day average (Zweig 1986) | prices |
| 205 | `long_term_reversal` | 5-year losers beat winners (De Bondt & Thaler 1985) | prices |
| 206 | `bab` | Betting against beta (Frazzini & Pedersen 2014) | prices |
| 207 | `split_drift` | Drift after forward splits (Ikenberry, Rankine & Stice 1996) | Yahoo splits |

## Next candidates (free data, could be built in a v10)

Ordered by prior plausibility × ease.

| Idea | Evidence | Data | Notes |
|---|---|---|---|
| **FOMC cycle**: stocks earn their premium in even weeks of the FOMC cycle (weeks 0, 2, 4, 6 after a meeting) | Cieslak, Morse & Vissing-Jorgensen (2019), JF | FOMC dates (`fomc_days` provider exists) | SPY timing, computed in advance. Different from the archived `fomc_drift`, which used only the pre-meeting day. |
| **Oil leads stocks**: monthly oil price changes predict stock returns negatively with a lag | Driesprong, Jacobsen & Maat (2008), JFE | FRED DCOILWTICO (free) | SPY timing. Investors underreact to oil news. |
| **Industries lead the market**: returns of some industries (retail, metals, finance) predict the market | Hong, Torous & Valkanov (2007), JFE | sector ETFs or sector-average returns | SPY timing, monthly. |
| **Wikipedia attention**: rising page views predict higher short-term returns (weekly long-short) | Moat et al. (2013), Sci. Rep.; Pyun (2025, SSRN); Behrendt, Peter & Zimmermann (2020) | Wikimedia pageviews API (free, July 2015+) | The development period is short (2015–2017). Ticker-to-article mapping via Wikidata SPARQL (P249). |
| **Congressional leaders' trades**: leadership trades are profitable, rank-and-file trades are not | Wei & Zhou (NBER); Belmont & Sacerdote; Chen & Sacerdote (2026, "uninformed retail") | House/Senate STOCK Act disclosures (free, 2012+) | Evidence is mixed. Test only leadership trades, with disclosure-date timing (up to 45 days late). |
| **CFO/CEO departures** (8-K item 5.02): an abrupt CFO exit is bad news | Mian (2001); Bushman et al. | EDGAR submissions (already cached for v9) | Item 5.02 also covers director changes, so the departure itself needs the filing text. That costs one fetch per event. |
| **Auditor changes** (8-K 4.01) and dismissals | Whisenant et al.; Schwartz & Soo (1996) | EDGAR | Rare events in large caps. |
| **SEC comment letters** (CORRESP/UPLOAD): firms under review underperform; insiders sell during reviews | Dechow, Lawrence & Ryans (2016), TAR | EDGAR submissions | Letters are released at least 20 business days after the review ends, so use the release date. |
| **Activist 13D filings** | Brav, Jiang, Partnoy & Thomas (2008): +7% around the filing, *no drift after* | EDGAR | Low prior for a post-filing buy; the move happens at or before the filing. |
| **Product recalls** (NHTSA vehicles, FDA drugs and devices): negative drift after large recalls | Jarrell & Peltzman (1985); Dranove & Olsen (1994) | NHTSA and openFDA APIs (free) | Needs a company-name-to-ticker map. |
| **FDA approvals and clinical-trial readouts** | Sharma & Lacey (2004) | openFDA, ClinicalTrials.gov (free) | Health-care sector only, event study. |
| **Government contract awards** | creative; few papers | USAspending.gov API (free, 2008+) | Defense and IT names. Awards vs market cap. |
| **Securities class actions** | Gande & Lewis (2009): negative drift | Stanford SCAC (scrapable listing) | Partly anticipated. |
| **13F breadth of ownership**: a fall in the number of institutional holders predicts low returns | Chen, Hong & Stein (2002), JFE | SEC Form 13F data sets (free, 2013Q2+) | CUSIP-to-ticker mapping via OpenFIGI (free API). Short development period. |
| **Best ideas of fund managers** (largest overweights) | Cohen, Polk & Silli (2010) | 13F data sets | As above. |
| **Real "Lazy Prices"**: text similarity of consecutive 10-Ks, not size | Cohen, Malloy & Nguyen (2020) | EDGAR full documents (free, ~30 GB for S&P 500 since 2001) | A larger download. Do it if `filing_size_change` shows promise. |
| **10-K readability (Fog index)**: hard-to-read reports hide bad news | Li (2008), JAE; Loughran & McDonald (2014) | as above | Same download as real Lazy Prices. |
| **Intraday momentum**: SPY's first half-hour return predicts its last half-hour | Gao, Han, Li & Zhou (2018), JFE | Alpaca minute bars (free with the account, 2016+) | Needs an intraday engine session. Cheap SPY trades. |
| **Weather and mood**: NYC sunshine and returns | Saunders (1993); Hirshleifer & Shumway (2003), JF | NOAA / Meteostat daily data (free) | Tiny effect, high turnover. A good "cheap, honest test". |
| **Daylight-saving weekends** | Kamstra, Kramer & Levi (2000), AER | computed | Two days a year, so too few events alone. Could be bundled into a calendar composite. |
| **Pre-holiday effect** | Ariel (1990) | NYSE calendar | Small exposure. Same composite idea. |
| **Off-exchange (non-ATS) volume share** as a retail-activity proxy | Boehmer, Jones, Zhang & Zhang (2021) use TAQ sub-penny trades | FINRA OTC transparency (free, weekly) | Published with a 2–4 week delay, so only slow signals would work. |
| **FINRA short interest** (twice a month) | Rapach, Ringgenberg & Zhou (2016), JFE: aggregate short interest predicts the market | FINRA (free, recent years); earlier years only via exchanges | Aggregate version for SPY timing if a long enough history can be scraped. |

## Follow-ups suggested by v9 (each would be a new, separately counted trial)

| Idea | Why | Notes |
|---|---|---|
| **FINRA short volume as retail-flow (reversed sign)** | v9's `short_volume` lost with alpha t −3.8 in the holdout and the same sign in development. Off-exchange "short" volume is market makers filling buyers' orders. | Pre-register the opposite direction. Expect high turnover (70×); test a monthly version to cut costs. |
| **R&D intensity, broader and within-industry** | `rd_intensity` passed but is concentrated (about 18 names) and driven by 2026. | Test it on top quintile, sector-neutral and R&D-capital (5-year amortised R&D stock, Lev & Sougiannis 1996) versions to see whether the effect is broad. Its forward record in `rd_intensity_sim` comes first. |
| **10-K text similarity** (real Lazy Prices) | The size proxy failed because exhibits dominate. | Needs the main 10-K document text (see below). |

## LLM-assisted ideas (forward test only, like `news_regime`)

An LLM knows what happened after its training data, so these cannot be backtested honestly. They run forward in simulated accounts.

- **10-K risk-factor diff:** each new 10-K, Claude compares Item 1A with last year's and rates "new material risks" from 0 to 1. Short high scores, long low. This is the LLM version of Lazy Prices.
- **8-K reader:** classify every new 8-K for S&P names as positive, negative or neutral, with a confidence. Trade a drift book like `news_movers`.
- **Earnings-release tone:** read the 8-K 2.02 press release (exhibit 99.1) and score the guidance changes.
- **Agent × quant:** extend `news_regime`'s combination rule to the v9 alt-data signals, so a stock needs both the agent's view and a supporting alt-data signal.

## Needs paid data (parked)

Options-implied skew and IV spreads (Xing, Zhang & Zhao 2010; Cremers & Weinbaum 2010); borrow fees; analyst revisions (I/B/E/S); earnings-call audio and text; credit-card spending; web and app traffic; satellite parking-lot counts; job postings; survivorship-free small-cap prices (Norgate, Sharadar). See ROADMAP §1.
