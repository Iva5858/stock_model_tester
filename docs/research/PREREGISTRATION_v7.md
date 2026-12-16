# Pre-registration v7: short-term trades in volatile stocks

Written 2026-12-16, before any v7 code or result. The owner asked for shorter-horizon trades in more volatile individual stocks, alongside the long-horizon strategies. Changes after this date are logged under Deviations.

## Idea

Large one-day moves in single stocks behave differently depending on whether there was news:
- **Moves without fundamental news tend to reverse.** They are liquidity and overreaction shocks, and buying from forced sellers earns a premium that is highest when volatility is high (Chan 2003; Nagel 2012; Da, Liu & Schaumburg 2014).
- **Moves with fundamental news tend to continue** (Chan 2003): the market underreacts.

**Related tested idea:** `st_reversal` (weekly, cross-sectional, sector-neutral long-short across all stocks) failed with 89× turnover and a 2 bps break-even cost. The v7 rules differ:
- they are event-driven, trading only extreme drops;
- only in the most volatile names, where the premium is largest;
- long only, with a fixed 5-session hold, so turnover is far lower.

## 1. `vol_reversal` (price only, backtested once): trial 182

- **Universe:** `sp500_pit` members that are `eligible` (95% price history over 252 sessions). "Volatile" means in the top 30% of eligible members by 63-session realised volatility, measured through the previous close.
- **Event:** on close d, the 1-day return r_d ≤ −max(4%, 2.5 × σ_daily), where σ_daily is the 63-session standard deviation through d − 1.
- **Position:** buy at the next close (engine lag 1) and hold while the event is in the last 5 sessions (d … d + 4). Each active name gets 5% of capital, at most 20 names. If more are active, the 20 most negative standardised drops are kept. Unused capital is held in SPY.
- **Category:** long-only stock strategy. The v4 verdict rule applies: alpha vs equal weight t ≥ 2 and holdout Sharpe above SPY. Costs: 5 bps a side on `sp500_pit`, as in v4–v6. The suite reports the break-even cost.
- **Forward testing:** whatever the verdict, it is paper traded in a simulated account unless the holdout Sharpe is below 0.30, the archive rule. A pass would not be required, because the owner asked for this kind of strategy to run forward; the verdict is reported as is.

## 2. `news_movers` (research agent + rule, forward test only): trial 183

- **Movers list:** each morning brief is given the previous session's big movers among the volatile names, with |r| ≥ max(4%, 2.5 × σ_daily), computed by code from daily closes. Each midday brief is given today's movers so far, from live prices against the previous close. Lists are capped at the 15 largest moves each way.
- **Agent classification:** for each mover the agent reports `news_driven` (bool), `fundamental` (bool: earnings, guidance, M&A, regulatory or legal, product, management), `category`, and `expected` (`reversal` / `drift` / `unclear`). It does not size or trade.
- **Rule:**
  - **Down mover with `fundamental` = false:** reversal buy, held 5 sessions.
  - **Up mover with `fundamental` = true and `expected` = `drift`:** drift buy, held 10 sessions.
  - **Everything else:** no trade (down on fundamental news, up without news, unclear).
  - **Sizing:** each active name 5%, at most 20 names, the newest first when over the cap. The rest goes to SPY. A brief with `market.stand_down` sends everything to cash. Long only.
  - **Timing:** a morning brief trades at the open (market-on-open orders); a midday brief trades at the close.
- **Why there is no backtest:** the classifier is an LLM that knows what happened after any past date (see PREREGISTRATION_news.md).
- **Evaluation:** the same windows and criteria as `news_regime` (126 and 252 trading days), plus a hit rate by bucket (reversal and drift picks vs SPY over their holding period). A useful by-product: `vol_reversal`'s forward record is the "no classifier" control for the reversal bucket.

## Accounts

Both run in $50k simulated accounts with the standard risk overlay: a 15% per-name stop and the 25% drawdown breaker. Both retire permanently at a 5% sleeve loss or a 10% drawdown, the same as `news_regime`. `news_movers` trades at the open and the close; `vol_reversal` trades at the close.

## Deviations

(none yet)
