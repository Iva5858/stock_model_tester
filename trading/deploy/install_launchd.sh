#!/usr/bin/env bash
# Install / remove the launchd agents on this Mac:
#   com.stockpredicting.trader    every account in trading/deploy/accounts/ (every 5 min; Alpaca
#                                 paper accounts need keys, simulated accounts do not)
#   com.stockpredicting.research  the news-research agent (every 10 min; needs `claude` logged in)
#   com.stockpredicting.discord   Jordan answers /strategies and /status in Discord (always on;
#                                 off until DISCORD_BOT_TOKEN is in .secrets.env)
#   com.stockpredicting.awake     keeps the Mac awake Mon-Fri 05:35-16:50 (caffeinate; no sudo).
#                                 Waking it at 05:30 needs one sudo command: scripts/wake_schedule.sh
#   trading/deploy/install_launchd.sh install | uninstall | status
# The Mac must be awake from 05:30 to 16:50 ET on trading days: the awake job keeps it up
# once running, and scripts/wake_schedule.sh sets the 05:30 wake. A missed pre-close means no trade
# that day (the pending rebalance is traded at the next run); the broker-side
# catastrophic stops still protect open positions.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LABELS="com.stockpredicting.trader com.stockpredicting.research com.stockpredicting.awake com.stockpredicting.discord"
case "${1:-}" in
  install)
    mkdir -p "$REPO/trading/state" "$HOME/Library/LaunchAgents"
    [ -f "$REPO/trading/deploy/.secrets.env" ] || echo "note: no trading/deploy/.secrets.env yet: Alpaca accounts are skipped, local shadow accounts still run"
    for LABEL in $LABELS; do
      DEST="$HOME/Library/LaunchAgents/$LABEL.plist"
      sed -e "s#__REPO__#$REPO#g" -e "s#__HOME__#$HOME#g" "$REPO/trading/deploy/launchd/$LABEL.plist.template" > "$DEST"
      launchctl unload "$DEST" 2>/dev/null || true
      launchctl load "$DEST"
      echo "installed $DEST"
    done ;;
  uninstall)
    for LABEL in $LABELS; do
      DEST="$HOME/Library/LaunchAgents/$LABEL.plist"
      launchctl unload "$DEST" 2>/dev/null || true
      rm -f "$DEST"; echo "removed $DEST"
    done ;;
  status)
    for LABEL in $LABELS; do launchctl list | grep "$LABEL" || echo "$LABEL not loaded"; done ;;
  *) echo "usage: $0 install|uninstall|status"; exit 2 ;;
esac
