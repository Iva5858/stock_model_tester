# Branches, CI and deployment

## Branch flow

```
agent/<topic> ──scripts/promote.sh──► staging ──owner review + merge──► main
  one branch (and git worktree)          runs on the deploy checkout     production
  per agent or task                      (paper / simulated only)        (owner approves)
```

- **Feature branches** (`agent/<topic>`, or any name other than `staging` and `main`):
  - Every agent or task works on its own branch in its own git worktree, so parallel agents never edit the same files on disk.
  - Commit often. Only the owner pushes.
- **staging:** feature branches are merged with `scripts/promote.sh <branch>`. That runs local CI against staging and then makes a `--no-ff` merge, so each feature stays one revertable merge.
- **main:** production. Only the owner merges `staging → main`, after reviewing `git log main..staging` and running `scripts/ci.sh --base main` on staging. Agents never merge into main.

## CI (local, `scripts/ci.sh`)

GitHub Actions is not used (no free minutes left), so CI runs on this machine before every merge:
1. **Tests:** the full suite, which includes the layer DAG test, the look-ahead tests and the trading-pipeline regressions.
2. **Secrets:** nothing in the diff looks like an Alpaca key, a Discord or Slack webhook, or an Anthropic key, and `.secrets.env` is not tracked.
3. **Attribution:** no `Co-Authored-By` or "Generated with" lines in the commits being merged.
4. **Behaviour fingerprint:** lists every strategy whose targets or returns change (`.claude/skills/cleanup-codebase/fingerprint.py`). A change is expected only for an intentional strategy change; anything else is a regression.

## Deployment on this Mac (now)

`scripts/deploy.sh staging` (later `main`):
- Points a **separate deploy checkout**, `~/stock_predicting-deploy`, at the tip of that branch in detached HEAD.
- Reinstalls the launchd jobs from it.
- Editing the development checkout therefore never changes what is trading.
- Runtime data is shared through symlinks into the development checkout: `.venv`, the price cache, `trading/state/`, `data/research/` and `.secrets.env`.
- Each deploy is appended to `trading/state/deploys.log`.

Two launchd jobs:

| Job | Every | Does |
|---|---|---|
| `com.stockpredicting.trader` | 5 min | every account in `trading/deploy/accounts/`: pre-open, pre-close, post-close when due |
| `com.stockpredicting.research` | 10 min | the morning (05:45 ET) and midday (13:45 ET) research briefs |

**Where each connection lives:**
- Alpaca: API keys in `trading/deploy/.secrets.env`.
- Discord (Jordan): a webhook URL in the same file.
- The research agent: this Mac's `claude` login.

All three are outbound calls from this machine. GitHub only stores code.

**Limits:**
- The Mac must be awake 05:45–09:30 and 13:45–16:40 ET on trading days.
- The deploy checkout shares state with the development checkout, so don't run the trader by hand from both at the same time.

## Deployment on a cloud VM (next)

- One small Linux VM runs two Docker containers, built from `trading/deploy/Dockerfile`:
  - **production:** follows `main`, with the Alpaca paper keys and the Discord webhook.
  - **staging:** follows `staging`, simulated accounts only, posting to a separate Discord channel.
- Each container has its own volume for `trading/state`, `data/research` and the price cache, with daily backups.
- Secrets live in env files on the VM, never in the repo.
- **Research agent:** needs Claude Code signed in on the VM. A long-lived subscription token (`claude setup-token`) or an `ANTHROPIC_API_KEY`.
- **Sizing:** one account run peaks at about 2.2 GB of memory (measured 2026-12-16, the `news_regime` account loading 539 tickers since 2000). Several accounts in one process, plus the `claude` CLI, need about 4 GB. 8 GB is comfortable.
