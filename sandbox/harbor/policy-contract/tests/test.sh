#!/usr/bin/env bash
set -eu
logs="${ROBOQUIZ_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$logs"
printf '0\n' > "$logs/reward.txt"
if python "$(dirname "$0")/grade.py" "${ROBOQUIZ_TASK_WORKDIR:-/app}/server.py" > "$logs/contract.log" 2>&1; then
  printf '1\n' > "$logs/reward.txt"
fi
cat "$logs/contract.log"
