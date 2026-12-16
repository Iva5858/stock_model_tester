---
name: cleanup-codebase
description: Periodic whole-repository cleanup for this quant research + trading repo. Finds and removes dead code, duplication, layer (DAG) violations, stale docs and drift between code and docs, without changing any strategy's behaviour or any pre-registered rule. Use when the user asks to clean up, tidy, de-spaghetti, refactor broadly or "do a cleanup pass" on the codebase (not just the latest diff; for that, /simplify exists).
---

# Cleanup codebase

A behaviour-preserving cleanup of the **whole** repository, done in small, verified commits. The built-in `/simplify` only looks at recent changes; this skill sweeps everything on a schedule (e.g. after each research suite).

## Hard rules (never break these)

1. **No behaviour change.** Results must be identical before and after: the same strategy targets, backtest returns, metrics and live orders. Any real bug you find is **reported, not silently fixed** inside a cleanup commit; fix it separately and say so.
2. **Pre-registered rules are frozen.** Never edit a strategy rule, default parameter or pass criterion that a `docs/research/PREREGISTRATION_v*.md` fixes. Never edit `results/` or the `RESULTS_v*.md` files.
3. **Archived strategies stay registered** (`strategy/library/archive/`), so old suites reproduce. You may tidy them, but not delete or unregister them.
4. **Schema stability:** never rename or remove keys in `metrics.json` / `suite.json` output; only add.
5. **Layer DAG and registries** from CLAUDE.md stay intact; `tests/test_layers.py` must pass.
6. **Safety code in `trading/` is not "simplified away".** That covers kill switch, live gate, reconciliation, idempotency and guards. Restructure it only with tests proving the same behaviour.
7. **Git:** work on the current feature branch, commit each chunk, **never push**, and follow CLAUDE.md's commit rules exactly. In particular there must be no AI or Claude attribution of any kind in commits.

## Procedure

### 0. Baseline
- `git status` must be clean (otherwise stop and ask). Note the branch.
- Run `.venv/bin/python -m pytest -q tests/` and record the pass count.
- Record a behaviour fingerprint to compare against at the end:
  ```bash
  .venv/bin/python .claude/skills/cleanup-codebase/fingerprint.py > /tmp/cleanup_before.json
  ```

### 1. Survey, in parallel
Launch read-only survey agents in parallel, one per area. Each returns a list of findings with file:line, category and a proposed change. They must not edit anything.
- **A: data/, features/, experiments/**
- **B: strategy/ (including library/ and archive/), evaluation/**
- **C: trading/, run.py, configs/, tests/**
- **D: docs:** README.md, CLAUDE.md, docs/STRATEGIES.md, docs/ROADMAP.md, docstrings vs code

Categories to look for:
- **dead code:** unused functions, classes, modules or imports. Check with `grep -rn "<name>"` across the repo, tests and configs, and remember registry decorators make things "used" by name.
- **duplication:** the same helper in several modules, so it belongs in `base.py` or a shared util within the *same* layer.
- **oversized functions:** more than about 80 lines, or doing several jobs; split them only if it is clearly clearer.
- **DAG or registry bypass:** direct imports of concrete classes where a registry or interface exists.
- **stale comments and docs:** wrong parameter values, removed features, a strategy missing from or extra in `docs/STRATEGIES.md`, README CLI/model tables that don't match `run.py` / the registries.
- **config drift:** yaml keys no code reads; code defaults that contradict configs.
- **tests:** duplicated fixtures, tests that can never fail, and missing tests for public functions.
- **leftover debugging:** prints, commented-out blocks, TODOs that are done.

Optional tools, if installed in `.venv` (do not add dependencies without asking): `ruff check --select F401,F841,E501,B`, `vulture --min-confidence 80`.

### 2. Plan
Merge the findings into one prioritized list. Drop anything that conflicts with the hard rules. Group the rest into small commit-sized chunks, one theme each, e.g. "remove dead helpers in data/", "dedupe calendar helpers", "sync README CLI table".

### 3. Apply chunk by chunk
For each chunk:
1. Make the change.
2. Run `.venv/bin/python -m pytest -q tests/`; everything must pass.
3. For any chunk touching `strategy/`, `experiments/`, `data/` or `trading/`, rerun the fingerprint and diff it against the baseline. It must be identical. If it isn't, revert the chunk.
4. Commit with a descriptive message.

Independent chunks in disjoint files may be done by parallel agents. The main session integrates them and runs the tests and fingerprint after each merge.

### 4. Docs sync (always last)
- `docs/STRATEGIES.md` lists exactly the active registry (`run.py alpha list`), with archived ones in its archive section.
- The README CLI, model and metric tables match the code.
- CLAUDE.md registries and DAG match `tests/test_layers.py`.
- If the graphify module is installed, run the rebuild command from CLAUDE.md.

### 5. Report
A short summary covering:
- what was removed, merged or renamed, with line counts before and after (`git diff --stat <baseline>..HEAD`)
- test counts before and after
- whether the fingerprint is identical
- **bugs found but not fixed**, each with a one-line recommendation
- anything skipped because of the hard rules
