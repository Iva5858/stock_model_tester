# Equity Strategy Research Platform

A Python research platform for testing stock-market strategies **honestly**: 53 active equity strategies (80 registered, 27 of them archived), a walk-forward machine-learning stock ranker, and 23 single-stock forecasting models, all run through one protocol. That protocol includes realistic trading costs, a one-day execution lag, an untouched holdout period, survivorship-bias measurement and multiple-testing correction.

**What it found (2018–2026 holdout, net of costs):** no strategy beat buy-and-hold SPY's Sharpe ratio by a statistically meaningful margin. Volatility targeting matched SPY's risk-adjusted return with **−20% max drawdown instead of −34%**. The ML ranker's predictive signal is real (monthly rank IC t = 3.2) but has **decayed by ~75% since 2006–11**. Full write-up: **[docs/research/FINDINGS.md](docs/research/FINDINGS.md)**; all tables: [docs/research/RESULTS.md](docs/research/RESULTS.md).

![Equity curves](docs/research/figures/equity_curves.png)

---

## Results

### Strategy suite (v3): holdout 2018-01 → 2026-12, out of sample

| Strategy | Idea (source) | Sharpe [95% CI] | CAGR | Max DD | Beta |
|---|---|---|---:|---:|---:|
| **SPY buy & hold** | benchmark | 0.59 [0.03, 1.23] | 12.9% | −34% | 1.00 |
| `sector_momentum` | top-3 sector ETFs by 12-1 return (Moskowitz & Grinblatt 1999) | 0.66 [0.13, 1.27] | 14.4% | −32% | 0.90 |
| `ml_ranker` | LightGBM cross-sectional stock ranker (Gu, Kelly & Xiu 2020) | 0.59 [−0.01, 1.21] | 15.2% | −43% | 1.11 |
| `vol_target` | constant-volatility SPY (Moreira & Muir 2017) | 0.57 [−0.03, 1.20] | 10.1% | **−20%** | 0.68 |
| `blend` | inverse-vol mix of rule-selected strategies | 0.52 [−0.04, 1.17] | 9.5% | −31% | 0.70 |
| `trend_vol` | 200-day trend filter × vol target | 0.46 [−0.17, 1.13] | 7.5% | **−18%** | 0.39 |
| `pca_stat_arb` | eigenportfolio residual mean reversion (Avellaneda & Lee 2010) | −0.74 | −1.4% | −20% | 0.04 |

Lessons from the full suite ([FINDINGS.md](docs/research/FINDINGS.md)):
- **Risk control survives out of sample; return enhancement mostly doesn't.**
- **Survivorship bias, measured:** naive equal-weighting of today's S&P 500 members shows a fake Fama-French alpha of 2.5%/yr (t = 3.8). Any long-only stock result has to clear that bar.
- **Costs kill fast strategies:** PCA stat-arb has a 0.89 *gross* Sharpe but breaks even at 4 bps one-way; the overnight anomaly breaks even at 1 bp.
- **Multiple testing:** with 156 variants tried, the best Sharpe expected from luck alone is about 1.1, and nothing clears it (Deflated Sharpe Ratio, Bailey & López de Prado 2014).

### Suites v4–v6: pre-registered, point-in-time universe

Twenty-four more ideas had their rules, parameters and pass criteria written down before any code ran ([v4](docs/research/PREREGISTRATION_v4.md), [v5](docs/research/PREREGISTRATION_v5.md), [v6](docs/research/PREREGISTRATION_v6.md)). Each was evaluated once on the 2018+ holdout ([v4 results](docs/research/RESULTS_v4.md), [v5 results](docs/research/RESULTS_v5.md), [v6 results](docs/research/RESULTS_v6.md)). **None passed genuinely.**

- **Best development strategy decayed out of sample:** `quality_value` had a development Sharpe of 1.19 and a holdout Sharpe of 0.39.
- **Near misses** (all go to paper trading, not tuning):
  - `dividend_increase`: Sharpe 0.61 vs SPY's 0.59, but alpha t = 1.5.
  - `corr_timing`: ties SPY's Sharpe with a smaller drawdown.
  - `trend_vol_panic`: a holdout-informed variant (its rule was written after the 2018+ holdout had been seen), so it counts as paper trading only.
  - `credit_timing` (v6): Sharpe 0.59 vs 0.59, max drawdown −22% vs −34%. It formally passes the timing rule, but by 0.002 Sharpe.
- **215 backtested trials in total** (plus 2 forward-only news strategies). The luck bar for the best development Sharpe is 1.18.
- **v7, short-term trades in volatile stocks:** `vol_reversal` (buy sharp drops, 5-day hold) failed: holdout Sharpe 0.35, max drawdown −57%. `news_movers` adds a research-agent news filter and is forward-tested only. See [FINDINGS §10](docs/research/FINDINGS.md).
- **v8, eight more published anomalies** (peer momentum, size lead-lag, Friday earnings drift, momentum after up markets, magic formula, MAX lottery, option-expiration week, Halloween): no pass and no near-miss. The best, `size_lead_lag`, had a holdout Sharpe of 0.56 vs SPY's 0.59 with alpha vs equal weight t = 0.9. Four were archived. See [FINDINGS §11](docs/research/FINDINGS.md).
- **v9, sixteen alternative-data rules** (EDGAR filing events, FINRA short volume, XBRL accounting, jobless claims, yield curve, CFTC positioning, lunar, breadth, long-term reversal, betting against beta, split drift): **the first pre-registered pass, `rd_intensity`** (long the top decile of R&D / market cap: holdout Sharpe 0.81 vs 0.59, alpha vs equal weight t = 2.4). It is fragile: 2026 carries the result, it holds about 18 names, and its development DSR is 0.59. `yield_curve_timing` and `breadth_timing` are near-misses. All three are paper-traded in simulation; seven others were archived. See [FINDINGS §12](docs/research/FINDINGS.md).
- **v10, ten more rules** (FOMC cycle, oil, broader R&D, gross profitability, asset growth, accruals, CFO departures, SEC comment letters, the pre-earnings premium, Wikipedia attention): **no pass**. Near-misses: `rd_broad` (the top quintile of R&D / market cap, alpha vs equal weight t = 1.98, just short of 2.0), `low_accruals` (t = 1.5) and `oil_timing` (Sharpe 0.55 vs 0.59). All three are paper-traded in simulation; four others were archived. See [FINDINGS §14](docs/research/FINDINGS.md).
- **From v11 the nine-check scorecard is the pass standard** (WINNER / PROMISING tiers, [PASS_STANDARD.md](docs/research/PASS_STANDARD.md)). Rescoring every earlier strategy found no WINNER and two PROMISING (`rd_intensity`, `trend_vol_panic`). See [FINDINGS §13](docs/research/FINDINGS.md).

See [FINDINGS §6–14](docs/research/FINDINGS.md).

### Single-stock forecasting (v1/v2)

Best challenger model per ticker under **expanding-window walk-forward OOS evaluation**, backtested with a sign-based long/short strategy and 10bps transaction costs, horizon = 1 day, 2006/2012–2023:

| Ticker | Model   | OOS R² vs. historical mean | Directional accuracy | Rank IC | Gross Sharpe | Net Sharpe (10bps) | Net max drawdown | Buy & hold Sharpe (same window) |
|--------|---------|----------------------------|-----------------------|---------|--------------|---------------------|-------------------|----------------------------------|
| AAPL   | XGBoost | **-0.137**                 | 49.1%                 | -0.030  | -0.06        | **-0.34**           | -95.7%            | 0.96                             |
| MSFT   | XGBoost | **-0.131**                 | 49.7%                 | 0.007   | 0.20         | **-0.13**           | -76.1%            | 0.74                             |
| TSLA   | XGBoost | **-0.263**                 | 50.2%                 | 0.000   | 0.11         | **-0.04**           | -89.6%            | 1.04                             |

*Artifacts: [`docs/headline_results/`](docs/headline_results/). These used the v2 per-sign-flip cost model; `strategy backtest` now charges costs proportional to traded notional, which makes these net figures slightly worse.*

None of the 20 single-stock models of v2 beat the prevailing historical-mean baseline OOS (all OOS R² < 0), the canonical Goyal & Welch (2008) result. That is why v3 moved to **cross-sectional** prediction, ranking stocks against each other, where relative forecasts cancel out market noise.

**The "Sharpe 1.51 / drawdown −99.99%" bug.** An earlier version reported an AAPL 21-day-horizon XGBoost run with Sharpe 1.51 and max drawdown −99.99%. Both were artifacts of overlapping returns. Each daily row held a 21-day forward return, so compounding every row counted each price move ~21 times, and annualising with √252 inflated the Sharpe by √21. Horizon-aware metrics now score non-overlapping returns: the same predictions give **Sharpe 0.32, max drawdown −43%**. A regression test guards it (`tests/test_strategies.py::test_overlapping_horizon_metrics_not_inflated`).

---

## Setup

```bash
uv venv .venv --python 3.12        # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt  # or: pip install -r requirements.txt
```

The first `alpha` command downloads ~27 years of daily prices for the S&P 500, sector ETFs and SPY (about 1 minute). It also fetches the T-bill rate and the Fama-French factors, and caches everything under `data/cache/prices/`.

Set your FRED API key to enable macroeconomic features (optional — degrades gracefully if unset):

```bash
export FRED_API_KEY=your_key_here
```

---

## Quick Start

```bash
# ── Strategy research (v3) ──
python run.py alpha list                                  # active strategies + sources (--all: archived too)
python run.py alpha backtest --strategy vol_target        # one strategy: dev / holdout / full stats
python run.py alpha backtest --strategy momentum --param long_short=true --param quantile=0.2
python run.py alpha sweep                                 # whole suite + grids + report (~10 min)
python run.py alpha report --suite-id suite_v7_main --tag _v7   # regenerate docs/research/RESULTS_v7.md
python run.py alpha signals --strategy sector_momentum --capital 10000   # today's target book (paper)

# ── Single-stock forecasting (v1/v2) ──
# Run all models for a single ticker
python run.py run-all --ticker AAPL --workers 4

# Run a single experiment
python run.py run --config configs/xgboost_aapl.yaml

# Walk-forward model selection → writes strategy_recommendation.yaml
python run.py strategy optimize --tickers AAPL,MSFT,TSLA

# Build a portfolio from latest predictions
python run.py strategy portfolio --tickers AAPL,MSFT,TSLA --allocator max_sharpe

# Backtest a model with transaction costs
python run.py strategy backtest --ticker AAPL --model XGBoost --cost-bps 10

# Tune hyperparameters with Optuna (walk-forward OOS R² objective)
python run.py experiments tune --ticker AAPL --model XGBoost --n-trials 50

# Evaluate a model at horizons 1, 5, and 21 days
python run.py experiments horizon-sweep --ticker AAPL --model XGBoost

# Migrate v1 results to v2 path format
python run.py migrate
```

---

## CLI Reference

### v1 Commands (unchanged)

| Command | Description |
|---------|-------------|
| `run --config <path>` | Run a single experiment from YAML |
| `run --config <path> --ticker TSLA` | Override the ticker at runtime |
| `run --config <path> --dry-run` | Validate config and data, skip fitting |
| `run-all --ticker AAPL` | Run all configs for one ticker |
| `run-all --tickers AAPL,TSLA,MSFT` | Run all configs × all tickers in parallel |
| `run-all --workers 4` | Parallel workers |
| `ensemble --ticker AAPL [--horizon 1]` | Equal-weight forecast combination across all regression models at one horizon |
| `report --ticker AAPL` | Generate interactive HTML dashboard |
| `report --tickers AAPL,TSLA,MSFT` | Multi-ticker reports |
| `compare --ticker AAPL` | Compare latest run per model |
| `compare --tickers AAPL,TSLA,MSFT --metric sharpe` | Cross-ticker pivot table |
| `list-results` | Table of all saved results |
| `list-models` | Print all registered models |

### v2 — Experiment Commands

| Command | Description |
|---------|-------------|
| `experiments tune --ticker AAPL --model XGBoost --n-trials 50` | Optuna hyperparameter search (walk-forward OOS R² objective). Best params saved to `configs/tickers/<TICKER>/<model>.yaml`. Study persisted to SQLite; resume with `--resume`. |
| `experiments horizon-sweep --ticker AAPL --model XGBoost` | Run model at h=1, h=5, h=21. Prints comparison table; results saved under `h1/`, `h5/`, `h21/` directories. |

### v2 — Strategy Commands

| Command | Description |
|---------|-------------|
| `strategy optimize --tickers AAPL,TSLA,MSFT` | Walk-forward model selection per ticker. Writes `./strategy_recommendation.yaml` (one file, all tickers). |
| `strategy portfolio --tickers AAPL,TSLA,MSFT --allocator signal_weighted` | Construct portfolio from latest predictions using a registered allocator. |
| `strategy backtest --ticker AAPL --model XGBoost --cost-bps 10` | Realistic backtest with transaction costs. Saves `equity_curve.csv` with gross/net/benchmark values. |

### v3 — Strategy Research Commands

| Command | Description |
|---------|-------------|
| `alpha list [--all]` | Active strategies with default universe, description and paper (`--all` adds archived ones) |
| `alpha backtest --strategy NAME [--param k=v ...] [--universe U] [--cost-bps B] [--config SUITE.yaml] [--refresh-data]` | Backtest one strategy; prints development, holdout and full-period statistics |
| `alpha sweep [--config configs/alpha/suite.yaml] [--suite-id ID] [--no-sensitivity] [--refresh-data] [--report/--no-report] [--report-tag _vN] [--highlight a,b]` | Run every config in the suite, the development-period parameter grids, cost sensitivity, Deflated Sharpe and the rule-based blend; writes `results/alpha/<suite_id>/` and the report |
| `alpha report [--suite-id ID] [--tag _vN] [--out DIR] [--highlight a,b,c]` | Rebuild `RESULTS{tag}.md` and figures from a stored suite. Without `--suite-id` it uses the latest suite, and without `--tag` it writes `RESULTS.md` (the frozen v3 report), so always pass both for a later suite |
| `alpha scorecard [--suites a,b] [--out docs/research/SCORECARD.md]` | Judge every non-reference strategy of the given suites (default: the v3 retest, then v4 onward) by the same nine robustness checks: holdout rule, development, rolling 3-year consistency, best-year dependence, last 3 years, COVID crash, costs, factor alpha, deflated Sharpe. Assigns the v11 tier (WINNER / PROMISING / FAIL, see `docs/research/PASS_STANDARD.md`) and runs the development-only selection test. A suite with `pass_standard: scorecard_v11` in its YAML uses the tier as its verdict; earlier suites keep their pre-registered rules. Each suite report also has its own scorecard, a year-by-year table, a recent / ex-COVID table and a rolling 3-year Sharpe chart |
| `alpha signals --strategy NAME [--param k=v ...] [--capital C] [--cached-data]` | Current target weights and share counts, for paper trading. Places no orders |

### v2 — Maintenance

| Command | Description |
|---------|-------------|
| `migrate` | Move v1 result directories (`results/<T>/<M>/<exp_id>/`) to v2 format (`results/<T>/<M>/h1/next_return/<exp_id>/`) and stamp `schema_version: 1`. Non-destructive; skips already-migrated dirs. |

---

## Results Structure (v2)

```
results/
├── AAPL/
│   ├── report.html
│   ├── comparison.csv
│   ├── optuna_XGBoost.db                 ← Optuna study (SQLite)
│   ├── XGBoost/
│   │   ├── h1/
│   │   │   └── next_return/
│   │   │       └── XGBoost_AAPL_20260511_120000/
│   │   │           ├── metrics.json          (schema_version: 2)
│   │   │           ├── predictions.csv
│   │   │           ├── config_snapshot.yaml
│   │   │           ├── equity_curve.csv      (backtest mode)
│   │   │           ├── shap_values.csv       (tree models)
│   │   │           └── feature_importance.csv
│   │   ├── h5/next_return/...
│   │   └── h21/next_return/...
│   └── XGBoostClassifier/
│       └── h1/direction/...
└── TSLA/
    └── ...
```

The `metrics.json` schema (v2):
```json
{
  "schema_version": 2,
  "ticker": "AAPL",
  "model": "XGBoost",
  "horizon": 5,
  "target": "next_return",
  "cv_method": "expanding",
  "rmse": 0.0089,
  "directional_accuracy": 0.542,
  "sharpe": 0.71,
  "oos_r2": 0.012,
  "n_train": 3800,
  "n_test": 950,
  "elapsed_s": 4.2
}
```

---

## Available Models (23 registered, plus the `ensemble` command)

### Baseline (3)
| Name | Description |
|------|-------------|
| `NaiveLastValue` | Predicts next return = last observed return |
| `RollingMean` | Predicts next return = rolling mean of last N returns |
| `HistoricalMean` | Full training set mean — the Goyal-Welch (2008) prevailing-mean OOS benchmark |

### Linear / Regularised (3)
| Name | Description |
|------|-------------|
| `Ridge` | Ridge regression (L2) |
| `Lasso` | Lasso regression (L1, implicit feature selection) |
| `ElasticNet` | Combined L1 + L2 |

### Tree-Based ML — Regression (5)
| Name | Description |
|------|-------------|
| `XGBoost` | Gradient boosted trees |
| `RandomForest` | Random forest |
| `SVR` | Support vector regression |
| `LightGBM` | Faster gradient boosting, leaf-wise splits |
| `CatBoost` | Gradient boosting with native categorical support |

### Tree-Based ML — Classification (4) — NEW in v2
| Name | Description |
|------|-------------|
| `LogisticRegressionClassifier` | Logistic regression; `predict()` → `{+1,-1}`, `predict_proba()` → `P(up)` |
| `XGBoostClassifier` | XGBoost classifier |
| `RandomForestClassifier` | Random forest classifier |
| `LightGBMClassifier` | LightGBM classifier |

All classifiers use `task = "classification"` and automatically select classification metrics when run.

### Classical Time Series (6)
| Name | Description |
|------|-------------|
| `ARIMA` | AutoRegressive Integrated Moving Average |
| `SARIMA` | Seasonal ARIMA (weekly seasonality via `m=5`) |
| `ETS` | Exponential smoothing |
| `GARCH` | ARMA-GARCH conditional mean forecast |
| `MonteCarlo` | GBM Monte Carlo — mean of N simulated return paths |
| `OrnsteinUhlenbeck` | Mean-reverting OU process |

### Regime Models (2)
| Name | Description |
|------|-------------|
| `HMM` | Gaussian Hidden Markov Model (3 regimes by default) |
| `MarkovSwitching` | Hamilton's Markov-Switching AR(1). Fixed 2026-12-16: it read the wrong fitted parameters, so MarkovSwitching results saved before that date are invalid; rerun them |

### Ensemble (1)
| Name | Description |
|------|-------------|
| `Ensemble` | Equal-weight average of all regression model predictions at one horizon. Run via `ensemble --ticker AAPL`. The literature finds combinations usually beat individual models OOS (rpaper_1, rpaper_2, rpaper_8). |

> **Note:** PyTorch-based models (LSTM, Transformer, TCN) are disabled due to an OpenMP conflict on macOS ARM. They were removed from the registry; re-adding them is a new `@register` model class.

---

## Config Schema (v2)

```yaml
schema_version: 2            # optional — omit for v1 compatibility

experiment:
  name: xgboost_aapl_macro_h5
  description: "XGBoost on AAPL, 5-day horizon, with macro features"

data:
  loader: yfinance            # yfinance | csv | fred
  ticker: AAPL
  start: "2004-01-01"
  end: "2024-01-01"

features:
  target: next_return         # next_return | next_close | direction (NEW)
  horizon: 5                  # NEW: 1 | 5 | 21 (default: 1)
  lags: [1, 2, 3, 5, 10]     # v1 flag-based features (backward-compatible)
  rolling_windows: [5, 10, 20]
  technical_indicators: true
  # v2 transform list (opt-in, overrides flag-based features when present):
  transforms:
    - lag_returns:   {lags: [1, 2, 3, 5, 10]}
    - rolling_stats: {windows: [5, 10, 20]}
    - volume_delta:  {}
    - technical:     {}
    - macro_fred:    {}       # requires FRED_API_KEY env var

model:
  name: XGBoost
  params:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.05

evaluation:
  cv_method: expanding        # holdout | expanding | rolling
  test_size: 0.2              # holdout only
  step_size: 21               # walk-forward refit frequency (trading days)
  min_train_size: 500
  metrics: [rmse, mae, r2, directional_accuracy, sharpe, oos_r2, rank_ic,
            max_drawdown, calmar_ratio]

seed: 42
```

**Backward compatibility:** v1 configs (no `schema_version`) run unchanged. The v2 `transforms` list and `horizon` field are opt-in. No existing config needs updating.

### `direction` target

For classification models, set `target: direction`. The target is `sign(close[t+h] − close[t])` encoded as `{+1, -1}`. Use with the `*Classifier` model names and `cv_method: expanding`.

---

## Metrics

### Regression Metrics

| Metric | Plain English | Direction | Research Basis |
|--------|--------------|-----------|----------------|
| `rmse` | Average prediction error | Lower | Standard |
| `mae` | Typical prediction error | Lower | Standard |
| `mape` | Typical error as a percentage of the actual value | Lower | Standard |
| `r2` | Predictive power | Higher | Standard |
| `directional_accuracy` | % of days the model correctly called up vs. down | Higher | Standard |
| `sharpe` | Risk-adjusted return of long/short strategy (horizon-aware: non-overlapping returns, annualised by 252/h) | Higher | Standard |
| `oos_r2` | Improvement in MSE over historical mean (Campbell-Thompson 2008) | Higher | fpaper_2, fpaper_3 |
| `rank_ic` | Spearman rank correlation between predictions and actuals | Higher | rpaper_5, rpaper_8 |
| `max_drawdown` | Worst peak-to-trough loss of long/short strategy (horizon-aware) | Closer to 0 | rpaper_5 |
| `calmar_ratio` | Annualised return ÷ absolute max drawdown (horizon-aware) | Higher | rpaper_5 |

For horizon h > 1, row *t* of `y_true` is the return from *t* to *t+h*, so adjacent rows overlap. `sharpe`, `max_drawdown` and `calmar_ratio` therefore take `horizon=h`, average over the h non-overlapping sub-series, and annualise with 252/h periods. `compute_metrics(..., horizon=h)` passes the horizon through; the experiment runner does this automatically.

### Classification Metrics (v2 — auto-selected for `*Classifier` models)

| Metric | Plain English | Direction |
|--------|--------------|-----------|
| `auc_roc` | Area under ROC curve | Higher |
| `log_loss` | Cross-entropy of predicted probabilities | Lower |
| `brier_score` | MSE of predicted probabilities vs. binary outcomes | Lower |
| `precision_up` | Precision of the up (+1) class | Higher |
| `recall_up` | Recall of the up (+1) class | Higher |
| `f1_up` | Harmonic mean of precision and recall (up class) | Higher |

### Portfolio & Backtest Metrics (v2 — `strategy backtest`)

| Metric | Description |
|--------|-------------|
| `gross_sharpe` / `net_sharpe` | Sharpe before / after transaction costs |
| `gross_calmar` / `net_calmar` | Calmar before / after costs |
| `gross_max_drawdown` / `net_max_drawdown` | Max drawdown before / after costs |
| `turnover_rate` | Fraction of rebalance steps that traded |

### Strategy Research Metrics (v3 — `evaluation/performance.py`)

| Metric | Description | Source |
|--------|-------------|--------|
| `sharpe`, `sortino` | Annualised, on returns in excess of the 13-week T-bill | Standard |
| `sharpe_ci95_lo/hi` | 95% stationary-bootstrap interval (mean block 21 days) | Politis & Romano (1994) |
| `psr_0` | Probabilistic Sharpe Ratio: P(true Sharpe > 0) given length, skew, kurtosis | Bailey & López de Prado (2012) |
| `dsr_dev`, `dsr_holdout` | Deflated Sharpe Ratio: P(true Sharpe > best expected from N lucky trials) | Bailey & López de Prado (2014) |
| `alpha_ann`, `alpha_t`, `beta` | Regression on SPY excess returns, Newey-West HAC t-stats | Newey & West (1987) |
| attribution | Fama-French 5 factors + momentum regression | Fama & French (2015); Carhart (1997) |
| `cagr`, `ann_vol`, `max_drawdown`, `max_dd_duration_days`, `calmar`, `worst_month` | Return and risk | Standard |
| `annual_turnover`, `avg_gross_exposure` | One-way traded notional per year; average Σ\|w\| | Standard |
| cost curve, break-even bps | Sharpe re-computed at 0–40 bps; cost where Sharpe hits zero | — |

---

## Strategy Layer (v2)

### Model Selection

`ModelSelector` reads walk-forward results through the `ResultsStore` interface and selects the best `(model, horizon)` per ticker by a configurable criterion (CLI default: `oos_r2`; the class default is `sharpe`). Selection is strictly OOS-safe.

```bash
python run.py strategy optimize --tickers AAPL,MSFT --criterion sharpe
```

Writes `./strategy_recommendation.yaml` — a fully-specified experiment config that can be passed directly to `run --config`.

### Portfolio Construction

Four registered allocators:

| Allocator | Description |
|-----------|-------------|
| `equal` | Equal weight across all tickers with non-zero signal |
| `signal_weighted` | Weight proportional to signal magnitude |
| `min_variance` | Minimum variance via scipy + Ledoit-Wolf shrinkage |
| `max_sharpe` | Maximum Sharpe tangency portfolio |

Default constraints: `max_position_weight=0.40`, `long_only=false` (short selling allowed).

### Backtesting

`Backtester` accepts arrays (not file paths). The CLI loads `predictions.csv` and passes arrays in. With horizon h > 1 it trades every h-th row, so each position is held for its full horizon. The default `proportional` cost model charges `bps × |Δposition|`, so a flip from long to short costs twice as much as opening a position.

```bash
python run.py strategy backtest --ticker AAPL --model XGBoost --cost-bps 10
```

Saves `equity_curve.csv` with `date`, `gross_value`, `net_value`, `benchmark_value` columns.

---

## FRED Macro Features (v2)

Add `macro_fred: {}` to the transforms list to include macroeconomic predictors:

- 10-year Treasury yield (`DGS10`)
- 3-month T-bill rate (`TB3MS`)
- Term spread (10y − 3mo)
- BAA corporate yield (`DBAA`)
- AAA corporate yield (`DAAA`)
- Default spread (BAA − AAA)
- CPI inflation (`CPIAUCSL`)

Requires `FRED_API_KEY` env variable. Responses are cached in `data/cache/fred/` with a 24-hour TTL. Publication lags are enforced per series. If FRED is unavailable, the transform logs a warning and continues without macro columns — the pipeline never fails.

---

## Hyperparameter Tuning (v2 — Optuna)

```bash
python run.py experiments tune --ticker AAPL --model XGBoost --n-trials 50
python run.py experiments tune --ticker AAPL --model XGBoost --n-trials 100 --resume
```

- Objective: walk-forward OOS R² (data loaded once; search runs over pre-built arrays)
- Study persisted to `results/<TICKER>/optuna_XGBoost.db` (SQLite) — resumable
- Best parameters written to `configs/tickers/<TICKER>/<model>.yaml`

Supported models: `XGBoost`, `LightGBM`, `CatBoost`, `RandomForest`, `Ridge`, `Lasso`, `ElasticNet`.

---

## Walk-Forward Evaluation

```yaml
evaluation:
  cv_method: expanding   # train grows from start; refit every step_size days
  # cv_method: rolling   # fixed-length sliding window
  step_size: 21
  min_train_size: 500
  window_size: 1000      # rolling only
```

Each fold re-fits the scaler on train data only. Predictions are aggregated across all folds before metrics are computed. The `step_size` defaults to 21 sessions (`evaluation.step_size` in the config).

---

## Strategy Research Layer (v3)

```
data/universe.py        @register_universe("sp500" | "sp500_pit" | "sp500_etfs" | "sector_etfs" | "spy") -> PricePanel
experiments/cross_sectional.py   @register_signal_provider("ml_scores")  walk-forward LightGBM ranker
experiments/provider_*.py        other signal providers (auto-discovered), e.g. v9:
    provider_edgar_events.py     EDGAR filing events (data/sec_filings.load_filings, point-in-time CIKs)
    provider_short_volume.py     FINRA Reg SHO daily short volume (data/finra_short.py, 2009+)
    provider_fundamentals.py     "accounting": CbOP, F-score, R&D / market cap from 10-K XBRL
    provider_timing_v9.py        jobless claims, yield curve, CFTC COT positioning (data/cftc_cot.py)
    provider_splits.py           Yahoo split ratios on ex-dates
strategy/library/       @register_strategy(...)  80 strategies (27 archived) -> target weights
strategy/engine.py      run_backtest(targets, returns, rf, EngineConfig)  drift, costs, borrow, cash yield, lag
strategy/research.py    SuiteRunner: dev/holdout split, cost grid, parameter grids, DSR, rule-based blend
evaluation/performance.py   Sharpe inference (PSR, DSR, bootstrap CI), Newey-West alpha, factor regression
evaluation/alpha_store.py   AlphaResultsStore interface (FileAlphaResultsStore)
evaluation/alpha_report.py  RESULTS.md + figures
```

**Engine conventions.** A target decided with data through the close of day *t* trades at the close of *t + execution_lag* (default 1) and earns from the next day. Weights drift between rebalances, and turnover is measured against the drifted book. Costs are `cost_bps × one-way traded notional`. Shorts pay `borrow_bps`/yr, positive cash earns the T-bill, and leverage pays T-bill + `financing_spread_bps`. Overnight strategies (`session="co"`) round-trip every day.

**Universes and survivorship.** `sp500` uses a dated snapshot of current constituents (`data/universes/`) and admits each stock only from its index "date added". Companies that left the index are missing, which biases long-only results upward. The suite measures this bias through `equal_weight`'s factor alpha. `sector_etfs` and `spy` have no survivorship bias.

**Strategies.** Every active strategy (what it does, why it should work, its results and deployment status) is described in [docs/STRATEGIES.md](docs/STRATEGIES.md); `python run.py alpha list` prints the registry.

**Look-ahead guard.** `tests/test_strategies.py::test_no_lookahead` runs every registered strategy on a full synthetic panel and on the same panel truncated at date *T*, and requires identical weights up to *T*. A new strategy that peeks at future data fails this test.

---

## Universe and Survivorship Bias

Stock strategies rank every eligible member of a universe on each rebalance date and hold the top group (and, when market-neutral, short the bottom group). The default stock universe is **`sp500_pit`**: the S&P 500 *as it was on each date* since 1996 (membership from the open [fja05680/sp500](https://github.com/fja05680/sp500) dataset, stored in `data/universes/`). Names that later left the index are included while they were members, and every name drops out on its removal date. A guard drops stints whose ticker was later reused by another company.

| Universe | Survivorship | Members/day |
|---|---|---|
| `sp500` | today's constituents from their add date (biased: no leavers) | ~500 by 2026, fewer earlier |
| `sp500_pit` | point-in-time membership; leavers included where free prices exist | 231 (2000) → 367 (2015) → ~480 (2025) priced |
| `sp500_etfs` | `sp500_pit` plus SPY and the 11 sector ETFs (for the news strategies) | as `sp500_pit` + 12 |
| `sector_etfs`, `spy` | none | 9 / 1 |

What it cannot fix: Yahoo keeps no prices for most delisted companies (≈590 of 760 removed stints), so price coverage of members is 47% in 2000, 68% in 2012 and 79% in 2017. Measured against RSP (the equal-weight S&P 500 ETF, survivor-free), an equal-weight book earned **+2.95%/yr** of excess return on `sp500` and **+2.02%/yr** on `sp500_pit` (2003-06 → 2017). About 1.5%/yr of residual bias is left after RSP's fees and rebalancing, and closing it needs paid delisted data (Norgate, EODHD, Sharadar, CRSP). Long-only strategies are therefore judged by their alpha over `equal_weight` on the *same* universe, which nets out most of the average bias. The engine charges a −30% delisting return when a held name's prices end early (Shumway 1997) and books price gaps when trading resumes.

## Production Trading (`trading/`)

```
trading/
├── core/      risk.py (stops, breaker, caps; shared with the backtest engine), config.py, orders.py
├── live/      broker.py (interface + registry), alpaca_broker.py, sim_broker.py, trader.py, calendar.py
├── backtest/  compare.py: a strategy with vs without the risk overlay
└── deploy/    main.py (CLI), signals.py, accounts/ (the scheduled accounts), production.yaml (template),
               research_agent.py, notify.py, scoreboard.py, watchdog.py, golive.py,
               install_launchd.sh + launchd/ (this Mac), Dockerfile (cloud VM)
```

**Timing matches the backtest.** At about 15:00 ET the trader computes the strategy's target from data through *yesterday's* close and sends its orders (whole shares). `orders.close_order` picks the order type:
- `moc` (the default; simulated accounts): **market-on-close** orders, filled at the official close, exactly as in the backtest.
- `market` (Alpaca accounts): **plain market orders**, sent between 15:00 and 15:48 ET and filled within seconds, so at a price up to an hour before the close. Alpaca paper does not fill market-on-close orders reliably (24 of 25 expired unfilled on 2026-12-16), and live accounts only get them with Alpaca's premium routing.

After the close it records fills and alerts on Discord if any order expired or was rejected. The risk overlay then judges the close; any exit it demands trades at the next close. That is the engine's `execution_lag=1`.

**Safety**
- **Paper by default.** Real money needs `broker.mode: live` *and* `TRADING_LIVE_CONFIRM=I_ACCEPT_REAL_MONEY_RISK` in the environment.
- **Risk limits**, all backtested in [docs/research/RISK_OVERLAY.md](docs/research/RISK_OVERLAY.md):
  - per-name 15% stop with a 21-session cooldown
  - 25% drawdown circuit breaker
  - 5% daily-loss halt on increases
  - position, gross and net caps; leverage is refused
- **Broker-side protection.** A GTC catastrophic stop (−30%) protects positions if this machine is down.
- **Run guards.**
  - A kill-switch file blocks new orders.
  - Stale-data and time-window gates stop late or outdated runs.
  - Fat-finger and turnover guards stop oversized orders.
  - Every phase runs at most once per day.
- **Records.** All state files (trader, simulator, notifier, equity history) are written atomically, and every decision goes to a JSONL journal. Deposits and withdrawals go to a reserve so they are never read as gains or losses.

**Research agent and trading at the open** (`trading/deploy/research_agent.py`, strategies `news_regime` and `news_movers`):
- **The agent.** Twice per trading day it runs Claude Opus 5.5 through headless Claude Code (`claude -p`, the logged-in subscription, web search and fetch only), with a 05:45 ET morning brief and a 13:45 ET midday brief.
- **The brief.** It is structured JSON: risk tone, sectors, single stocks, events, and a multi-horizon watchlist carried forward between runs. It also includes a full Markdown report. Everything is saved in `data/research/` and summarised on Discord.
- **The rule.** A fixed rule turns each brief into positions. The account trades at the open (market-on-open orders, enabled with `schedule.phases: [pre_open, pre_close, post_close]`) and at the close. Rules are in [PREREGISTRATION_news.md](docs/research/PREREGISTRATION_news.md).
- **Retirement.** Any account can retire itself permanently: `retire: {max_loss: 0.05, max_drawdown: 0.10}` liquidates and stops it. `python -m trading.deploy.main retire off --config trading/deploy/accounts/<account>.yaml` re-enables it.
- **Commands.**
  - `python -m trading.deploy.research_agent run --kind morning --force` runs a brief now.
  - `python -m trading.deploy.research_agent show` prints the latest brief and the watchlist.
  - `trading/deploy/install_launchd.sh install` installs four jobs: the trader, the research agent, the keep-awake job and the Discord bot (see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).
  - `python -m trading.deploy.main health` checks the last sessions (PASS/FAIL); `scoreboard` prints every account against SPY (posted to Discord on Fridays).

**Slack / Discord notifications** (`trading/deploy/notify.py`). Put an incoming-webhook URL in `TRADING_ALERT_WEBHOOK` in `.secrets.env`; Slack or Discord is detected from the URL.
- **Alerts:** an aborted run, rejected orders, a stop or circuit-breaker action. Each distinct alert is sent at most once a day.
- **Digests:** after each trading phase (pre-open, pre-close), the orders sent for each account; after the close, each account's equity and day P&L.
- `python -m trading.deploy.main notify-test` sends a test message.

**Discord bot: `/strategies` and `/status`** (`trading/deploy/discord_bot.py`, launchd job `com.stockpredicting.discord`). Jordan also answers two read-only slash commands:
- `/strategies` lists every running account. For each, it gives what the strategy does and its verdict in plain words (both taken from `docs/STRATEGIES.md`: the strategy's "What:" line and its summary-table status) and its return since start against SPY.
- `/status` shows the scoreboard.

It only answers you, and no command can trade. Setup, once:
1. In the [Discord Developer Portal](https://discord.com/developers/applications), create an application, open **Bot** and reset/copy the token.
2. Under **OAuth2 → URL Generator**, tick `bot` and `applications.commands`, then open the generated URL to add the bot to your server.
3. In Discord, turn on **Settings → Advanced → Developer Mode**. Right-click your name → Copy User ID; right-click the server → Copy Server ID.
4. Add these lines to `trading/deploy/.secrets.env`:
   - `DISCORD_BOT_TOKEN=...`
   - `DISCORD_OWNER_ID=...`
   - `DISCORD_GUILD_ID=...`
   - optionally `DISCORD_CHANNEL_ID=...`, to answer in one channel only.
5. Re-run `trading/deploy/install_launchd.sh install` (or `scripts/deploy.sh staging`).

Without a token the job exits and stays off. `python -m trading.deploy.main discord-bot --print strategies` prints the answer locally.

```bash
cp trading/deploy/.secrets.env.example trading/deploy/.secrets.env   # add Alpaca *paper* keys
python -m trading.deploy.main run --phase pre-close --dry-run --force-time   # see the orders it would send
python -m trading.deploy.main backtest-risk          # overlay vs none, development period
python -m trading.deploy.main notify-test            # check the Slack / Discord webhook
trading/deploy/install_launchd.sh install            # run every 5 min on this Mac (job decides what is due)
python -m trading.deploy.main status                 # every account; also: kill on|off, retire status
python -m trading.deploy.main flow --amount -500 --config trading/deploy/accounts/<account>.yaml
```

`production.yaml` is only a template: the scheduled accounts are the files in `trading/deploy/accounts/`. Without `--config`, commands act on every account file; the two that change one account's state (`flow`, `retire off`) require exactly one `--config`.

Branches, local CI, the deploy checkout and the VM plan: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

On a cloud VM: `docker build -f trading/deploy/Dockerfile -t trader .`, then run it with `--env-file trading/deploy/.secrets.env` and a volume for `trading/state` (the container runs the `daemon` loop). The research agent is not in the container: on a VM it needs its own scheduled job (`python -m trading.deploy.research_agent run --kind auto`, with `claude` logged in), or the news accounts go to cash once their brief is stale.

## Adding New Components

### New model
```python
from models.base_model import BaseModel, register

@register("MyModel")
class MyModel(BaseModel):
    name = "MyModel"
    task = "regression"   # or "classification"
    search_space = {"alpha": {"type": "float", "low": 0.001, "high": 10.0, "log": True}}

    def fit(self, X_train, y_train): ...
    def predict(self, X_test): ...
    def get_params(self): return {}
```

Import it in `models/__init__.py`. It is automatically picked up by `run-all`, `list-models`, and `experiments tune`.

### New data loader
```python
from data.base_loader import BaseLoader, register_loader

@register_loader("myapi")
class MyAPILoader(BaseLoader):
    def load(self, **kwargs) -> pd.DataFrame: ...
```

### New feature transform
```python
from features.base_transform import FeatureTransform, register_transform

@register_transform("my_transform")
class MyTransform(FeatureTransform):
    task = "both"
    def fit_transform(self, df, feat, is_train): ...
```

### New strategy
```python
from strategy.library.base import BaseStrategy, StrategySignal, register_strategy, rebalance_mask, sparse_targets

@register_strategy("my_strategy")
class MyStrategy(BaseStrategy):
    default_universe = "sp500"
    description = "One line on what it does."
    reference = "Author (year) 'Title'"
    defaults = {"lookback": 126}
    grid = {"lookback": [63, 126, 252]}      # explored on the development period only

    def generate(self, panel, inputs=None) -> StrategySignal:
        score = panel.close / panel.close.shift(self.params["lookback"]) - 1   # data up to t only
        weights = ...                                                          # date x ticker
        return StrategySignal(sparse_targets(weights, rebalance_mask(panel.close.index, "M")))
```
No import edit is needed: `strategy/library/` imports every module in it. Pre-register the rule in `docs/research/PREREGISTRATION_vN.md`, then add `- {strategy: my_strategy}` to a new `configs/alpha/suite_vN.yaml` (the older suite files are frozen). The look-ahead test picks it up automatically.

### New universe
```python
from data.universe import register_universe, _build

@register_universe("nasdaq100")
def nasdaq100(start="2000-01-01", end=None, refresh=False):
    return _build("nasdaq100", tickers, sectors, start, end, refresh)
```

### New allocator
```python
from strategy.allocators.base_allocator import BaseAllocator, register_allocator

@register_allocator("my_allocator")
class MyAllocator(BaseAllocator):
    def allocate(self, signals, cov_matrix, constraints): ...
```

---

## Ticker-Specific Hyperparameter Overrides

```
configs/tickers/<TICKER>/<config_filename>.yaml
```

The override is deep-merged on top of the base config. Only specify the keys that differ.

```yaml
# configs/tickers/TSLA/xgboost_aapl.yaml
model:
  params:
    n_estimators: 300
    max_depth: 8
features:
  lags: [1, 2, 3, 5, 10, 20]
```

---

## Architecture

Strict dependency DAG — no layer imports from a layer above it:

```
run.py (CLI — only place all layers converge; loads panels and hands them to strategy/)
    │
    ├── strategy/      ← evaluation/ (+ experiments/); never touches data/ or features/
    ├── experiments/   ← imports data/, features/, models/, evaluation/
    ├── evaluation/    ← pure math; no project imports
    ├── models/        ← pure ML; no project imports
    ├── features/      ← imports data/ only
    └── data/          ← no project imports
```

The `strategy/` layer reads all experiment results through the `ResultsStore` interface and writes suite results through `AlphaResultsStore`. Strategies receive price panels by duck typing (`PanelLike` protocol), so they never import `data/`.

---

## Running Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

337 tests, all passing offline (synthetic data only). The table lists the main files.

| Test file | Coverage |
|-----------|----------|
| `test_baseline.py` | Baseline model predict/fit |
| `test_metrics.py` | All 16 metrics including classification |
| `test_feature_pipeline.py` | Feature shapes, no-leakage, dates |
| `test_integration.py` | Full pipeline smoke test (4 models) |
| `test_config.py` | Config validation |
| `test_cli.py` | CLI command smoke tests |
| `test_registry.py` | Registry completeness |
| `test_layers.py` | The dependency DAG (AST check of every import) |
| `test_trading_pipeline.py`, `test_risk.py`, `test_pre_open_retire.py` | Trader phases, risk overlay, market-on-open, retirement, every account config |
| `test_news_regime.py`, `test_short_term.py` | Research briefs, the news strategies, big-move detection |
| `test_notify.py`, `test_ops_monitoring.py` | Discord/Slack notifier, scoreboard, watchdog, health, go-live gate |
| `test_classification.py` | Direction target, classification metrics, classifier predict/proba |
| `test_results_store.py` | v1/v2 path detection, filtering, load_predictions/load_metrics |
| `test_strategies.py` | No-look-ahead check for every strategy, exposure bounds, engine lag/costs/drift/cash/leverage, PSR/DSR/bootstrap, overlapping-horizon regression |
