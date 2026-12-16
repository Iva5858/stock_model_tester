# Roadmap: where an edge could still come from

Status after suites v3–v10: 215 backtested trials plus 2 forward-only news strategies. One fragile pre-registered pass (`rd_intensity`, v9) and nine near-misses are being paper-traded. From v11, strategies pass on the nine-check scorecard ([PASS_STANDARD.md](research/PASS_STANDARD.md)). Next: two prediction-market experiments (Kalshi contracts as an asset; their odds as stock signals), each with its own pre-registration (see [STRATEGIES.md](STRATEGIES.md)). Public daily-price anomalies on large US stocks are heavily arbitraged.

The concrete, paper-by-paper idea backlog (what is in suite v9, the next free-data candidates, LLM forward tests, paid-data ideas) is in [research/IDEAS.md](research/IDEAS.md). The themes below are ordered by how plausibly they lead somewhere new, *given what this framework already does well*: point-in-time data, pre-registration, honest costs, and a live pipeline. Every one plugs in through an existing registry, so the "integration" column names the registry it uses.

## 1. Better data, same research loop (highest value)

| Idea | Why it might help | Integration | Cost |
|---|---|---|---|
| Survivorship-free prices (Norgate, EODHD, Sharadar) | Removes the ~1.5%/yr residual bias. Opens up the Russell 1000/2000, where anomalies are less arbitraged. | `@register_loader` + `@register_universe` | ~$20–60/month |
| Intraday bars (Alpaca, free with the account, 2016+) | Intraday momentum (the first half-hour predicts the last; Gao, Han, Li & Zhou 2018). Better execution research: MOC vs VWAP. | New loader + `session="intraday"` in the engine | free |
| Options-implied data (put/call skew, implied-vol spreads) | Option traders are informed: Xing, Zhang & Zhao (2010) on skew; Cremers & Weinbaum (2010) on IV spreads. | `@register_signal_provider` | paid (ORATS, CBOE DataShop) |
| Short interest and borrow fees | High short interest predicts low returns (Rapach, Ringgenberg & Zhou 2016). | provider | FINRA short interest is free (twice monthly); borrow fees are paid |
| 10-K/10-Q text changes ("Lazy Prices") | Firms whose annual report text changes a lot underperform (Cohen, Malloy & Nguyen 2020). | SEC full text (free) + provider | free, large download |
| News and sentiment (GDELT, SEC 8-K item mix) | Event-driven drift. The repo already parses 8-K items. | provider | free (GDELT) |

## 2. Better use of what we already have

- **Forecast combination across the near-misses:** inverse-volatility or equal weights *fixed in advance*. `combo` already does this. Forward paper results will show whether diversification beats SPY on risk-adjusted terms.
- **Execution alpha:** compare market-on-close with VWAP or limit orders in paper trading. On a small account the costs saved can matter more than the signal.
- **Tax-aware rebalancing:** for a taxable account, harvest losses and avoid short-term gains. This is real money saved, not alpha.
- **Regime conditioning, pre-registered:** fix one regime variable in advance (e.g. credit spreads, from v6) and test whether the long-only books work only in one regime.
- **Capacity and turnover research:** cost break-even analysis per strategy already exists. Add a market-impact model (square-root law) before any size-up.

## 3. Other asset classes the framework can host

The engine, risk overlay, journal, scheduler and broker registry are asset-agnostic. What changes per asset is the data loader, the universe and, for some, the payoff model.

| Asset | Fit | What is new |
|---|---|---|
| Sector / country / factor ETFs | Very good: no survivorship bias, low costs | Universes only (`@register_universe`) |
| Futures (via ETFs, or a futures broker) | Good: trend-following across asset classes is the best-documented anomaly (Moskowitz, Ooi & Pedersen 2012) | Contract roll handling; broker adapter |
| Crypto (Alpaca supports it) | Works technically (24/7 session) | Calendar, costs and custody risk; much weaker literature |
| Prediction markets (Kalshi; Polymarket where legal) | Different problem: binary contracts with a known payoff date | A new broker adapter **and** a binary-payoff engine. Strategies are forecasting/calibration, not factor investing. See below. |

### Kalshi / Polymarket

**Alpaca does not offer either.**

- **Kalshi** is a CFTC-regulated US exchange with its own REST/WebSocket API and a demo environment. It would be a new `@register_broker("kalshi")` adapter.
- **Polymarket** is crypto-based: USDC on Polygon, with a CLOB API. US access has been restricted in the past. Check its current legal status for your state before using it.

**What carries over from this repo:**
- the risk module (position caps, kill switch, drawdown breaker)
- the journal and state handling
- the scheduler and deploy setup
- the registry pattern

**What does not:**
- the price-panel engine: contracts settle at 0 or 1 and have no dividends or borrow costs
- every stock strategy

Edges there come from calibrated probability models (polls, weather or economic-release nowcasts) versus market prices, and from fee and liquidity awareness. That is a separate research track and a separate `prediction_markets/` package with its own engine.

## 4. Engineering upgrades

- **Monitoring dashboard:** partly done. `scoreboard`, `health` and the watchdog report P&L, missed runs and alerts; still missing: paper vs backtest tracking error. It reads the JSONL journals.
- **Alerts:** Slack or Discord webhook. Already supported: set `TRADING_ALERT_WEBHOOK`.
- **Cloud VM:** the Dockerfile and `daemon` are ready. Move once paper trading is stable, so the Mac sleeping can't miss a run.
- **Results store:** SQLite behind the `AlphaResultsStore` interface (CLAUDE.md plans the same for `ResultsStore`), so cross-suite queries are easy.
- **CI:** done locally: `scripts/ci.sh` (tests, secrets, attribution, behaviour fingerprint) gates every promote to staging. Hosted CI can come back when GitHub Actions minutes are available.

## Rule for anything new

Write it down in `docs/research/PREREGISTRATION_vN.md` **before** coding. Debug on development data only, run the holdout once, and update [STRATEGIES.md](STRATEGIES.md) in the same commit.
