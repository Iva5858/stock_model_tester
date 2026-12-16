#!/usr/bin/env bash
# Install / remove the trader as a launchd agent on this Mac. It runs every account in
# trading/deploy/accounts/ (Alpaca paper accounts need keys; simulated shadow accounts do not).
#   trading/deploy/install_launchd.sh install | uninstall | status
# The Mac must be awake 15:00-16:40 ET on trading days (System Settings ->
# Battery/Energy: prevent sleep, or `pmset repeat wakeorpoweron MTWRF 14:55:00`
# in Eastern-time-equivalent local time). A missed pre-close means no trade
# that day (the pending rebalance is traded at the next run); the broker-side
# catastrophic stops still protect open positions.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LABEL=com.stockpredicting.trader
DEST="$HOME/Library/LaunchAgents/$LABEL.plist"
case "${1:-}" in
  install)
    mkdir -p "$REPO/trading/state" "$HOME/Library/LaunchAgents"
    [ -f "$REPO/trading/deploy/.secrets.env" ] || echo "note: no trading/deploy/.secrets.env yet: Alpaca accounts are skipped, local shadow accounts still run"
    sed "s#__REPO__#$REPO#g" "$REPO/trading/deploy/launchd/$LABEL.plist.template" > "$DEST"
    launchctl unload "$DEST" 2>/dev/null || true
    launchctl load "$DEST"
    echo "installed $DEST" ;;
  uninstall)
    launchctl unload "$DEST" 2>/dev/null || true
    rm -f "$DEST"; echo "removed $DEST" ;;
  status)
    launchctl list | grep "$LABEL" || echo "not loaded" ;;
  *) echo "usage: $0 install|uninstall|status"; exit 2 ;;
esac
