# Pre-registration: `news_regime` (LLM research brief → fixed rule)

Written 2026-12-16, before the first brief existed. Changes after this date are logged under Deviations.

## Why this is pre-registered differently

Every earlier strategy was developed on 2003–2017 and judged once on 2018+. An LLM strategy cannot be tested that way. A model asked "what did the news on 2020-03-09 mean?" already knows what happened next, so any historical backtest is contaminated by look-ahead in the model itself. There is also no point-in-time archive of the news it reads. Therefore:

- **There is no backtest.** `generate()` trades only where a real brief exists.
- **The test is forward paper trading only.** It started 2026-12-16 in the simulated account `news_regime_sim`. Each brief is saved with its timestamp before it is traded (`data/research/briefs/`), so the record cannot be edited after the fact.

## Roles

- **Research agent** (`trading/deploy/research_agent.py`):
  - Runs Claude Opus 5.5 through headless Claude Code (`claude -p`), with web search and fetch only.
  - Writes two briefs per trading day: `morning` (from 05:45 ET, traded at the open) and `midday` (from 13:45 ET, traded at the close).
  - Each brief contains:
    - market risk score s ∈ [−1, 1] and confidence c ∈ [0, 1]
    - a stand-down flag
    - scores for the 11 sector ETFs
    - up to 25 S&P 500 stocks with dated catalysts
    - events
    - a watchlist across daily, weekly, monthly and yearly horizons, carried forward every run
    - a full Markdown report and sources
  - The agent never sizes or places trades.
- **Rule** (`strategy/library/news_regime.py`): fixed parameters.
  - Stand-down, or no brief in the last 3 days: **cash**.
  - Exposure E = clip(0.5 + 0.5·s·c, 0, 1). A neutral or unsure brief means 50% invested.
  - Stocks (40% of E): names with score × confidence ≥ 0.4 that are S&P 500 members with a price, at most 10. Each gets 0.4·E/10 (at most 4% of capital).
  - Sectors (30% of E): ETFs with score ≥ 0.3, at most 3, each 0.3·E/3.
  - SPY gets the rest of E. Long only.
- **Account** (`trading/deploy/accounts/news_regime_sim.yaml`):
  - $50k simulated, with the same risk overlay as the other accounts.
  - Hard retirement: permanent liquidation and stop if the sleeve loses 5% from its start, or falls 10% from its peak. Only a human can re-enable it (`retire off`).

## Hypothesis and evaluation (fixed now)

**H1:** The brief adds information beyond holding the market, so the account's risk-adjusted return beats SPY's over the same days.

**Evaluation dates:** after 126 trading days (about 2027-06-17) and again after 252.

**Metrics, from the account's own daily equity (net of simulated fills at official opens and closes; no commission model):**
1. Sharpe vs SPY over the same days, with a block-bootstrap CI. A daily risk-free rate is not subtracted for either.
2. Max drawdown vs SPY.
3. Calibration: the Spearman correlation between s·c and SPY's open-to-close return (morning briefs) or close-to-next-close return (midday briefs).
4. Stock-pick hit rate: the share of picks that beat SPY over the next 5 sessions.
5. Turnover.

**Pass (all three):**
- Sharpe above SPY's, with the bootstrap lower bound of the Sharpe difference above −0.25 at 126 days.
- Calibration correlation above 0 with p < 0.10.
- Not retired.

A pass means "keep paper trading to 252 days". It never means real money on its own.

**Fail:** the account retires, or misses at 252 days. On a fail the strategy is archived, not tuned.

## What is counted as a trial

This is trial **181**. Changing the prompt, the model, the rule parameters or the retirement limits after a result has been seen counts as a new trial. It is logged here and restarts the 126-day clock.

## Known limitations

- The fills are simulated at official prices: no slippage, no queue risk on opening orders. Real market-on-open fills differ.
- The model and web search change over time; Anthropic updates models. The record is of "this pipeline as it ran", not of a fixed model.
- With one account and about 2 rebalances a day, 126 days is short. A small true edge will not be distinguishable from luck. The criteria above are deliberately loose because this is a screening test.

## Deviations

- **Amendment A (2026-12-16, before any brief was scored or traded).** Prompt version 2 makes politics and geopolitics explicit research areas, each with its own report section:
  - US government, tariffs, sanctions, regulation and elections
  - wars and US-China relations
  - global central banks
  - commodities and supply-chain shocks
  
  It also asks the agent to trace each development to the sectors and stocks it affects. The first brief (2026-12-16 midday) was written with version 1. Every brief records its `prompt_version`. No result had been seen, so this does not count as a new trial.
