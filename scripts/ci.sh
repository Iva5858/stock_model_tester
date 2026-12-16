#!/usr/bin/env bash
# Local CI (stands in for GitHub Actions). Run before every merge into staging or main.
#   scripts/ci.sh                 # check the working tree against staging
#   scripts/ci.sh --base main     # ... against main (before promoting staging -> main)
# Checks: full test suite (incl. the layer DAG and look-ahead tests), no secrets in the
# diff, no Claude/Anthropic attribution in commits, and a behaviour fingerprint diff that
# lists every strategy whose targets or returns would change (expected only for
# intentional strategy changes; anything else is a regression).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
BASE=staging
[ "${1:-}" = "--base" ] && BASE="$2"
PY="$REPO/.venv/bin/python"
fail=0
step() { printf '\n== %s\n' "$1"; }

step "tests"
"$PY" -m pytest -q -p no:cacheprovider 2>&1 | tail -3 || fail=1

step "secrets in diff vs $BASE"
if git diff "$BASE"...HEAD -- . ':(exclude)*.example' ':(exclude)scripts/ci.sh' | grep -nE '^\+.*(APCA-|PK[A-Z0-9]{16,}|discord(app)?\.com/api/webhooks/[0-9]{15,}/|hooks\.slack\.com/services/T[A-Z0-9]{8,}/|sk-ant-[a-zA-Z0-9])' ; then
  echo "FAIL: something that looks like a key or webhook URL is in the diff"; fail=1
else echo "ok"; fi
if git ls-files | grep -E '(^|/)\.secrets\.env$'; then echo "FAIL: secrets file is tracked"; fail=1; fi

step "commit attribution vs $BASE"
if git log "$BASE"..HEAD --format='%an %ae%n%B' | grep -niE 'co-authored-by|generated with|noreply@anthropic'; then
  echo "FAIL: attribution lines in commits"; fail=1
else echo "ok"; fi

step "behaviour fingerprint vs $BASE"
tmp="$(mktemp -d)"
git worktree add -q --detach "$tmp/base" "$BASE"
ln -s "$REPO/.venv" "$tmp/base/.venv"
mkdir -p "$tmp/base/.claude/skills/cleanup-codebase"           # older bases lack the script
cp -n .claude/skills/cleanup-codebase/fingerprint.py "$tmp/base/.claude/skills/cleanup-codebase/" 2>/dev/null || true
"$PY" .claude/skills/cleanup-codebase/fingerprint.py > "$tmp/head.json"
( cd "$tmp/base" && "$PY" .claude/skills/cleanup-codebase/fingerprint.py > "$tmp/base.json" ) || echo '{}' > "$tmp/base.json"
"$PY" - "$tmp/base.json" "$tmp/head.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
print("added:", sorted(set(b) - set(a)) or "none")
print("removed:", sorted(set(a) - set(b)) or "none")
print("CHANGED behaviour:", changed or "none")
PY
git worktree remove --force "$tmp/base"; rm -rf "$tmp"

if [ "$fail" = 0 ]; then printf '\nCI PASSED\n'; else printf '\nCI FAILED\n'; exit 1; fi
