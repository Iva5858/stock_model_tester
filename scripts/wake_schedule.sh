#!/usr/bin/env bash
# Prints (does not run) the one command that wakes this Mac before the trading day.
cat <<'TXT'
The trading jobs need the Mac awake on weekdays from 05:45 to about 16:40 US/Eastern.

1. Wake it every weekday at 05:30 (macOS allows one repeating wake schedule; this needs your password):

   sudo pmset repeat wakeorpoweron MTWRF 05:30:00

   Check it with:  pmset -g sched        Remove it with:  sudo pmset repeat cancel

2. Keep it awake after that: the launchd job com.stockpredicting.awake runs
   `caffeinate -i -s` from 05:35 to about 16:50 on weekdays (installed by
   trading/deploy/install_launchd.sh; no password needed).

3. Leave the lid open, or keep it on power with an external display: a MacBook
   with the lid closed and no display sleeps regardless.

The watchdog posts a Discord alert when it notices a gap (the Mac slept or a run was missed).
TXT
