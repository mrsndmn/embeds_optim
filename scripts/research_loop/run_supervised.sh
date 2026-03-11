#!/usr/bin/env bash
# Run the research loop bot under a simple supervisor so that /restart works.
#
# Usage: from project root,
#   ./scripts/research_loop/run_supervised.sh --experiment_slug MY_EXP   # first run
#   ./scripts/research_loop/run_supervised.sh   # later runs (uses saved experiment)
#
# When the bot receives /restart in Telegram, it exits with code 77 and this
# script starts it again. Other exit codes are passed through (no restart).
#
# Requires: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, and optionally
# TELEGRAM_ADMIN_USER_ID (comma-separated). .env in scripts/research_loop/
# is loaded by the Python process.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

RESTART_EXIT_CODE=77

while true; do
  EXIT=0
  PYTHONPATH=./src python -m scripts.research_loop "$@" || EXIT=$?
  if [ "$EXIT" -eq "$RESTART_EXIT_CODE" ]; then
    echo "Bot exited with restart code ($RESTART_EXIT_CODE), restarting in 2s..."
    sleep 2
  else
    exit "$EXIT"
  fi
done
