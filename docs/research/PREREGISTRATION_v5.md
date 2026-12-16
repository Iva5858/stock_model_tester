# Pre-registration: strategy suite v5

**Written 2026-12-16, before any v5 strategy was coded and before any v4 result was seen.** The v4 sweep was running in the background while this was written; its output had not been opened. Every rule, parameter and pass criterion below is fixed. Changes after results are seen go in "Deviations" and count as extra trials.

## Why these ideas

v3 (21 strategies) and v4 (13) cover the textbook factors, calendar effects and event-driven signals. v5 tries seven less-crowded mechanisms from the literature, each buildable from data we already have: daily open, close and volume, SEC 8-K earnings dates, dividend history, and the point-in-time S&P 500. None needs a parameter search.

## Common protocol (as v4, on the point-in-time universe)

- Development period: start of data → 2017-12-31. Holdout: 2018-01-01 → latest close. Holdout statistics are produced once, by the final `alpha sweep`.
- **Universe: `sp500_pit`.** This is point-in-time S&P 500 membership, with removed names included where free prices exist; see README "Universe and Survivorship Bias".
- Engine:
  - Execution lag 1 day.
  - Costs 5 bps one-way on stocks, 2 bps on SPY.
  - Borrow 50 bps/yr; cash earns the T-bill rate.
  - A −30% delisting return applies when a held name's prices end early.
- **No parameter grids.** Each idea runs at the single setting below.
- Outside data is used point-in-time: only from the first close after it was public.
- Multiple-testing bar: prior suites v3 + v4 count (`prior_suites: [suite_v3_main, suite_v4_main]`).

## Hypotheses and fixed rules

| # | Config label | Rule (fixed) | Expected sign / mechanism |
|---|---|---|---|
| 1 | `volume_shock` | Weekly, decided at the first session of each week. Score = mean volume over the last 5 sessions ÷ median daily volume over the 63 sessions before them. Long the top decile of eligible names, equal weight. | + : high-volume return premium. A volume shock raises a stock's visibility and investor base (Gervais, Kaniel & Mingelgrin 2001). |
| 2 | `frog_in_pan` | Monthly. Momentum PRET = return from t−252 to t−21. Among names in the top quintile of PRET, information discreteness ID = sign(PRET) × (% negative days − % positive days) over the same window. Long the half with the lowest ID (most continuous). Equal weight. | + : investors under-react to information that arrives in small, continuous pieces (Da, Gurun & Warachka 2014). |
| 3a | `overnight_momentum` | Monthly. Score = sum of overnight log returns ln(open_t / close_{t−1}) from t−252 to t−21. Long the top decile, equal weight. | + : overnight-return persistence, the "tug of war" between overnight and intraday clienteles (Lou, Polk & Skouras 2019). |
| 3b | `overnight_momentum_ls` | As 3a, plus short the bottom decile; dollar neutral (0.5 / 0.5). | + |
| 4 | `earnings_season` | Daily. Expected announcement session E = last observed 8-K item 2.02 event session d0 + 63 sessions (one quarter). Long names whose E falls in the next 5 sessions, through E + 1. Equal weight; if fewer than 10 names, the rest is in SPY. | + : earnings-announcement premium. Stocks earn more in the weeks they are expected to announce (Frazzini & Lamont 2007; Barber, De George, Lehavy & Trueman 2013). |
| 5 | `dividend_increase` | Event = an ex-dividend date whose cash amount is ≥ 1.10 × the previous ex-dividend amount, where the previous one was 20–400 days earlier. Long from the first session after the ex-date for 60 sessions. Equal weight; if fewer than 10 names, the rest is in SPY. | + : post-dividend-increase drift (Michaely, Thaler & Womack 1995). |
| 6 | `corr_timing` | Monthly. ρ̄ = average pairwise correlation of daily returns among eligible members over the last 63 sessions, computed as (σ²_ew − mean σ²_i / N) / (mean σ_i² − mean σ²_i / N) using equal-weight index variance. Hold SPY at 1.0 when ρ̄ is above the median of its own history so far (at least 756 sessions of history), else 0.5 SPY / 0.5 T-bills. | + : high average correlation predicts high market returns, because it is a priced risk (Pollet & Wilson 2010). |

7 configurations (miscounted as 8 / 177 when first written; see deviation 5). Total trials for the Deflated Sharpe Ratio: v3 (156) + v4 (13) + v5 (7) = **176**.

## Pass criteria (same as v4)

A strategy **passes** only if all of its criteria hold on the **holdout**:

- **Long-only** (1, 2, 3a, 4, 5): annualised alpha against **equal_weight** on the same universe, with Newey-West t ≥ 2.0, **and** net Sharpe above SPY's.
- **Market-neutral** (3b): net Sharpe ≥ 0.5 and Probabilistic Sharpe Ratio ≥ 0.95.
- **SPY timing** (6): net Sharpe above SPY's **and** max drawdown no worse than SPY's.

A holdout pass with a development-period Deflated Sharpe Ratio below 0.5 is **"promising, not established"**. A pass with DSR ≥ 0.5 is **"established"**. Either way the next step is forward paper trading through `trading/`, not real money.

## Deviations

Clarifications made while implementing, before any v5 result was produced.

1. **`corr_timing`, formula notation:** "mean σ_i²" in the denominator means the square of the mean volatility, (mean σ_i)². That is the equal-correlation identity, checked in `tests/test_v5.py`. At least 20 names must have a full window. The book trades the SPY column of the `sp500_pit` panel.
2. **`earnings_season`, timing:** "E in the next 5 sessions, through E+1" is the *decision* window: target rows are set on sessions E−5 … E+1. With the 1-day lag, the position is held over the closes E−3 … E+2, so the announcement session is inside it. The EAR provider marks an event on d0+1, so d0 is that session minus 1. A name with no observed announcement yet is never picked.
3. **`dividend_increase`, ex-dates:** an ex-date that is not a session maps to the next session. Amounts are yfinance's split-adjusted cash dividends; special dividends count as dividends (rule applied literally).
4. **`frog_in_pan`:** returns of exactly 0 count as neither positive nor negative. The "half" is chosen with the median ID among the winners (≤ median is in). At least 5 names are needed to trade.
5. **Trial count correction (bookkeeping, logged after the run):** v5 has 7 configurations, not 8 (rows 1, 2, 3a, 3b, 4, 5, 6). The suite counted 156 + 13 + 7 = **176** trials, and the luck bar is 1.09.
6. **`dividend_increase`, hold start (found by the second code review, after the run):** the book is *decided* on the ex-date close, so with the engine's 1-day lag the position is bought at the close of ex+1 and earns from ex+2. That is one session later than "long from the first session after the ex-date". The tested version is the slightly conservative one and is the one paper-traded; it is not re-run.
