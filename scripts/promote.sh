#!/usr/bin/env bash
# Merge a feature branch into staging after local CI passes (no checkout of staging needed).
#   scripts/promote.sh <feature-branch>          # feature -> staging (CI vs staging)
# staging -> main is the owner's approval step: review `git log main..staging`, run
#   scripts/ci.sh --base main   (on staging)   and merge it yourself, then scripts/deploy.sh main.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
BR="${1:?usage: promote.sh <feature-branch>}"
[ "$BR" = staging ] || [ "$BR" = main ] && { echo "promote feature branches only"; exit 2; }
tmp="$(mktemp -d)"
trap 'git worktree remove --force "$tmp/w" 2>/dev/null || true; rm -rf "$tmp"' EXIT
git worktree add -q --detach "$tmp/w" "$BR"
ln -s "$REPO/.venv" "$tmp/w/.venv"
( cd "$tmp/w" && scripts/ci.sh --base staging )
git worktree remove --force "$tmp/w"
git worktree add -q "$tmp/w" staging
( cd "$tmp/w" && git merge --no-ff --no-edit "$BR" )
echo "merged $BR into staging ($(git rev-parse --short staging)). Deploy with: scripts/deploy.sh staging"
