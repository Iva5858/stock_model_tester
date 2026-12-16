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

Four launchd jobs:

| Job | Every | Does |
|---|---|---|
| `com.stockpredicting.trader` | 5 min | every account in `trading/deploy/accounts/`: pre-open, pre-close, post-close when due |
| `com.stockpredicting.research` | 10 min | the morning (05:45 ET) and midday (13:45 ET) research briefs |
| `com.stockpredicting.discord` | always on | Jordan answers `/strategies` and `/status` in Discord (off until `DISCORD_BOT_TOKEN` is set) |
| `com.stockpredicting.awake` | Mon–Fri 05:35 | `caffeinate -i -s` for 11h15m (until about 16:50), so the Mac stays awake through the trading day |

**Where each connection lives:**
- Alpaca: API keys in `trading/deploy/.secrets.env`.
- Discord (Jordan): a webhook URL in the same file for posts, and a bot token plus your user id for the `/strategies` and `/status` commands.
- The research agent: this Mac's `claude` login.

All three are outbound calls from this machine. GitHub only stores code.

**Keeping the Mac awake:**
- The keep-awake job only prevents sleep once the Mac is awake. Waking it needs one command with your password. `scripts/wake_schedule.sh` prints it:

  ```
  sudo pmset repeat wakeorpoweron MTWRF 05:30:00
  ```

  Check it with `pmset -g sched`; remove it with `sudo pmset repeat cancel`.
- Leave the lid open, or keep the Mac on power with an external display. A closed MacBook with no display sleeps regardless.
- Don't run the trader by hand from both the deploy checkout and the development checkout at the same time: they share state.

## Monitoring

- **Daily digests** (Discord): orders at the open and the close; after the close, each account's equity, day P&L and return since start against SPY over the same days.
- **Weekly scoreboard**: Fridays after the post-close.
  - Return since start, SPY over the same days, the difference, max drawdown, and Sharpe once there are 20 days (marked noisy below 126).
  - On demand: `python -m trading.deploy.main scoreboard` (add `--post` to send it).
  - The data is `trading/state/<account>/equity.csv`, one row per post-close.
- **Watchdog**: runs after every scheduler tick and alerts (once a day per problem) when:
  - a pre-open hasn't run by 09:35 ET, a pre-close by 15:55, or a post-close by 17:00;
  - a research brief is missing (morning by 09:05, midday by 14:55; only when an account trades on briefs);
  - the scheduler skipped more than 20 minutes between 05:30 and 17:00 ET (the Mac slept or the job stopped).
  
  Retired accounts and a set kill switch are not reported as missed.
- **Health review**: `python -m trading.deploy.main health --days 5`. For every account and session it shows:
  - which phases ran;
  - orders and rejects;
  - reconciliations (splits, open fills) and position mismatches;
  - skips with reasons, errors in `trader.log`, retirement and alerts (`trading/state/<account>/alerts.jsonl`);
  - research-brief presence.
  
  It ends with PASS or ATTENTION and exits non-zero on ATTENTION. Run it daily during the first week.

## Go-live checklist (real money)

Paper results are evidence that the pipeline works, not that a strategy has an edge. Before any real money:

1. **Paper period.** At least 21 sessions (about a month) on the paper or simulated account that will be copied, and `health` passing for the last 5 sessions.
2. **Review.** The scoreboard is understood: no unexplained losses, rejects or mismatches, and the drawdown is no deeper than 15%.
3. **Small sleeve.** A new account file with `broker.mode: live`, a small `capital.max_capital`, `retire` limits set, and `go_live.paper_record_account` naming the paper account.
4. **Both gates.**
   - The software gate: `go_live` checks the paper account's session count, drawdown, retirement and recent mismatch or run-failure alerts. It refuses to build a live broker otherwise and alerts on Discord.
   - The human gate: `TRADING_LIVE_CONFIRM=I_ACCEPT_REAL_MONEY_RISK` in `.secrets.env`.
5. **Kill switch.** `python -m trading.deploy.main kill on` blocks new orders immediately. Existing positions keep their broker-side protective stops.
6. **Rolling back.**
   - Delete `TRADING_LIVE_CONFIRM` from `.secrets.env`, or set `broker.mode: paper`. The next run refuses live trading.
   - Run `kill on` to stop trading now.
   - Close positions in the Alpaca dashboard if needed.
   - To restore earlier code: revert the bad merge on a new branch, promote it with `scripts/promote.sh`, then run `scripts/deploy.sh staging`. (`deploy.sh` only deploys the tip of `staging` or `main`.)

## Deployment on a cloud VM (next)

- One small Linux VM runs two Docker containers, built from `trading/deploy/Dockerfile`:
  - **production:** follows `main`, with the Alpaca paper keys and the Discord webhook.
  - **staging:** follows `staging`, simulated accounts only, posting to a separate Discord channel.
- Each container has its own volume for `trading/state`, `data/research` and the price cache, with daily backups.
- Secrets live in env files on the VM, never in the repo.
- **Research agent:** needs Claude Code signed in on the VM. A long-lived subscription token (`claude setup-token`) or an `ANTHROPIC_API_KEY`.
- **Sizing:** one account run peaks at about 2.2 GB of memory (measured 2026-12-16, the `news_regime` account loading 539 tickers since 2000). Several accounts in one process, plus the `claude` CLI, need about 4 GB. 8 GB is comfortable.
