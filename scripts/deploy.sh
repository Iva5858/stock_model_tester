#!/usr/bin/env bash
# Point the deploy checkout (what launchd runs) at the tip of staging or main.
#   scripts/deploy.sh staging | main
# The deploy checkout is a separate git worktree (default ~/stock_predicting-deploy) in
# detached HEAD, so editing the development checkout never changes what is trading.
# Runtime data (price cache, trading state, research briefs, secrets, venv) is shared
# through symlinks to the development checkout.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REF="${1:?usage: deploy.sh staging|main}"
DEPLOY="${DEPLOY_DIR:-$HOME/stock_predicting-deploy}"
cd "$REPO"
[ "$REF" = staging ] || [ "$REF" = main ] || { echo "deploy staging or main only"; exit 2; }
if [ ! -d "$DEPLOY" ]; then
  git worktree add -q --detach "$DEPLOY" "$REF"
else
  git -C "$DEPLOY" checkout -q --detach "$REF"
fi
link() { mkdir -p "$(dirname "$DEPLOY/$1")"; [ -L "$DEPLOY/$1" ] || { rm -rf "$DEPLOY/$1"; ln -s "$REPO/$1" "$DEPLOY/$1"; }; }
mkdir -p "$REPO/trading/state" "$REPO/data/research" "$REPO/data/cache"
for p in .venv data/cache trading/state data/research trading/deploy/.secrets.env; do link "$p"; done
echo "$REF $(git rev-parse --short "$REF") $(date '+%F %T')" >> "$REPO/trading/state/deploys.log"
"$DEPLOY/trading/deploy/install_launchd.sh" install
echo "deployed $REF ($(git rev-parse --short "$REF")) to $DEPLOY"
