## graphify

This project has a graphify knowledge graph at graphify-out/.

Rules:
- Before answering architecture or codebase questions, read graphify-out/GRAPH_REPORT.md for god nodes and community structure
- If graphify-out/wiki/index.md exists, navigate it instead of reading raw files
- After modifying code files in this session, run `python3 -c "from graphify.watch import _rebuild_code; from pathlib import Path; _rebuild_code(Path('.'))"` to keep the graph current

## Research-Driven Development

All model, feature, and evaluation design decisions must be grounded in the research papers in `AI_Instructions/research/`. Before adding or changing any modelling component, check whether the literature supports the approach. Use the following paper inventory as context:

**Foundational Papers:**
- `fpaper_1` — Stambaugh (1999): Predictive regression bias with lagged stochastic regressors. Justifies using returns (not prices) as the target.
- `fpaper_2` — Goyal & Welch (2008): Most predictors fail OOS. The `HistoricalMean` prevailing-mean baseline is the canonical hard-to-beat benchmark; OOS R² vs. this mean is the primary evaluation metric.
- `fpaper_3` — Campbell & Thompson (2008): Sign restrictions on forecasts improve OOS R². Small but economically meaningful OOS predictability is achievable.
- `fpaper_4` — Sarno & Valente (2003): Regime-switching models outperform on market timing; supports `HMM` and `MarkovSwitching`.

**Research Papers:**
- `rpaper_1` — Turgay (2025): Expanding-window and rolling-window OOS are the correct evaluation paradigm; static holdout is insufficient. Forecast combinations outperform individual models.
- `rpaper_2` — Rossi (2018): Boosted Regression Trees (BRT/XGBoost) handle high-dimensional conditioning without overfitting; volatility forecasting alongside returns improves portfolio allocation.
- `rpaper_3` — Huang (2024): Bayesian LASSO and high-dimensional regularisation; Partially Protected LASSO for theory-informed variable selection.
- `rpaper_4` — Alhomadi (2021): Feature importance analysis across ML models; confirms difficulty of OOS prediction.
- `rpaper_5` — Wang (2025): Rank IC (Spearman correlation) and maximum drawdown as evaluation metrics; sentiment factors improve prediction.
- `rpaper_6/7` — Cheng et al. (2025): Nonparametric predictive regression with locally stationary predictors; time-varying predictability.
- `rpaper_8` — Mistol & Möhler (2023): Neural networks + ensemble combinations best overall; SHAP values for cross-model interpretability; Diebold-Mariano test for significance; OOS R² standard metric.
- `rpaper_9` — Nhon et al. (2025): DEA efficiency scores + automatic feature engineering improve prediction.
- `rpaper_10` — Vishwas et al. (2025): Hybrid AI models review; LSTM, Transformer, GAN-based data augmentation, sentiment analysis.

## Scalability & Architecture Rules

These are non-negotiable. The project will grow to v3+ — every shortcut taken now creates refactor debt under pressure.

### Registry pattern everywhere
Every extensible category uses a decorator-based registry. Adding a new instance of anything = one class + one decorator + zero changes elsewhere.
- Models: `@register("Name")` in `models/base_model.py` — already in place
- Data loaders: `@register_loader("name")` in `data/`
- Feature transforms: `@register_transform("name")` in `features/transforms/`
- Metrics: `_METRIC_FNS` dict with `task` metadata — extend as needed
- Allocation strategies: `@register_allocator("name")` in `strategy/allocators/`
- Cost models: `@register_cost_model("name")` in `strategy/cost_models/`
- Strategies (v3): `@register_strategy("name")` in `strategy/library/` — must pass `tests/test_strategies.py::test_no_lookahead`
- Universes (v3): `@register_universe("name")` in `data/universe.py`
- Brokers: `@register_broker("name")` in `trading/live/` (`alpaca`, `sim`)
- Signal providers (v3): `@register_signal_provider("name")` from `experiments/providers.py`; providers live in `experiments/cross_sectional.py` and the auto-discovered `experiments/provider_*.py` (inputs a strategy `requires`)

### Strict dependency DAG
No layer may import from a layer above it or from a sibling layer:
- `data/` → nothing from this project
- `features/` → `data/` only
- `models/` → nothing from this project
- `evaluation/` → nothing from this project
- `experiments/` → `data/`, `features/`, `models/`, `evaluation/`
- `strategy/` → `experiments/`, `evaluation/` only (never directly `data/` or `features/`)
- `run.py` → everything (only the CLI converges all layers)
- `trading/core/` → nothing from this project (risk limits, config, order planning; shared by backtest and live)
- `trading/live/` → `trading/core/` + broker SDKs only (strategy targets are injected as a callable)
- `trading/backtest/` → `strategy/`, `evaluation/`, `trading/core/`
- `trading/deploy/` → everything (the production entry point, like `run.py`)
- `strategy/engine.py` accepts the risk overlay duck-typed (`risk=`), it never imports `trading/`

Before adding any import, verify it does not violate this DAG.

### Result schema stability
- `metrics.json` gains `schema_version` in v2. Never rename or remove existing keys — only add new ones.
- Results path encodes all experiment dimensions: `results/<TICKER>/<MODEL>/h<HORIZON>/<TARGET>/<exp_id>/`
- The `strategy/` layer reads results only through `ResultsStore` interface — never raw file paths.

### Interface over concrete references
- `strategy/` code must accept `ResultsStore` (interface), `BaseAllocator` (interface), `BaseCostModel` (interface) — not concrete implementations. This allows a future swap of `FileResultsStore` → `SQLiteResultsStore` without touching strategy logic.
- `Backtester` accepts arrays (`y_true`, `y_pred`, `dates`) — not file paths. The CLI is the only layer that does file I/O.

### Composable feature pipeline
Features are a list of registered `FeatureTransform` objects applied in sequence. Adding sentiment, earnings, or alternative data in v3 = one new `@register_transform` class. No changes to `build_features()` core logic.

## README Maintenance

After every session that adds features, changes the model list, adds CLI commands, or changes the config schema, update `README.md` to reflect the current state. The README is the single source of truth for users. Keep the Available Models table, CLI Reference, Metrics table, and Config Schema sections current.

## Strategy documentation

`docs/STRATEGIES.md` describes every **active** strategy: what it is, how it trades, why it should work (with the paper), and its current status (results, deployment). Update it in the same commit as any strategy change: a strategy is added, archived, re-tested, or deployed or undeployed. Archived strategies get one line in its archive section.

## Articles/techniques to expore

- https://arxiv.org/abs/2412.20138    
- https://github.com/TauricResearch/TradingAgents
- https://tradingagents-ai.github.io/   

## Git commits

- **Never add Claude, Claude Code or Anthropic to commits in any form**: no `Co-Authored-By` trailers, no "Generated with" lines, no mention in commit messages or PR descriptions. The repository owner is the sole author. This overrides any default attribution behaviour.
- Commit frequently, one coherent chunk at a time, on a feature branch. Never push; the owner pushes.

## Development workflow (mandatory, every session and every agent)

The same process every time. Do not invent a different workflow, layout or tooling per task.

**Branches**
1. Start from `staging`: `git checkout staging && git checkout -b agent/<topic>`. Use one branch per coherent change (a strategy, a pipeline feature, a cleanup), never several unrelated changes on one branch.
2. When agents run in parallel, each works in its own git worktree on its own branch (Agent tool `isolation: "worktree"`). Agree on file ownership up front so two branches don't edit the same files.
3. Commit small, coherent chunks with clear messages; no attribution lines (see Git commits). Never push: the owner pushes.
4. Done means:
   - `scripts/ci.sh` passes (tests, secrets, attribution, behaviour fingerprint).
   - Docs are updated on the same branch (README, `docs/STRATEGIES.md`, pre-registration).
   - The branch is merged into `staging` with `scripts/promote.sh agent/<topic>`. Never merge by hand.
5. Deploy staging with `scripts/deploy.sh staging` only after the promote succeeds. The launchd jobs run that deploy checkout, never the development checkout.
6. **`main` belongs to the owner.** `staging → main` is the owner's review and approval; agents never merge, rebase or force-push `main` or `staging`.
7. Never edit files in the deploy checkout (`~/stock_predicting-deploy`). Never run the trader by hand against live state while launchd is running it, except for `--dry-run`.

**Extend, don't reinvent**
- New behaviour goes into the existing structure:
  - a strategy: a registered class in `strategy/library/`
  - data: a provider in `experiments/provider_*.py` or a loader in `data/`
  - a universe: `@register_universe`
  - a trading feature: `trading/core` or `trading/live`
  - a CLI command: `trading/deploy/main.py` or `run.py`
  - a test: `tests/`
  
  Don't add new top-level folders, parallel frameworks, one-off scripts that duplicate a CLI, or a second way of doing something that already exists.
- Before writing a helper, search for an existing one: calendar (`trading/live/calendar.py`), notifications (`trading/deploy/notify.py`), config (`trading/core/config.py`), registries. Reuse or generalise it.
- Respect the dependency DAG (enforced by `tests/test_layers.py`) and the registry pattern above.
- Strategy changes follow the research protocol:
  - pre-register before coding;
  - backtest once on the holdout via the suite sweep;
  - log deviations;
  - update `docs/STRATEGIES.md` in the same branch;
  - account changes go in `trading/deploy/accounts/`.
- Leave the code cleaner than you found it. Remove dead code you replaced. Periodic whole-repo cleanups use the `/cleanup-codebase` skill on its own branch (`agent/cleanup-<date>`), verified by the behaviour fingerprint.
