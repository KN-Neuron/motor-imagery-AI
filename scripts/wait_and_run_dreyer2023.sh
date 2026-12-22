#!/usr/bin/env bash
# Wait for the Dreyer2023 download (pid $1) to finish, check that every subject is there, then run
# scripts/run_dreyer2023.sh. Log: results/dreyer2023/run.log
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/dreyer2023}"
while kill -0 "$1" 2>/dev/null; do sleep 60; done
n_ok=$(grep -c " ok$" "$ROOT/download.log")
echo "$(date +%H:%M:%S) download finished: $n_ok/87 subjects ok"
if [ "$n_ok" -ne 87 ]; then
  echo "missing subjects, not starting the run:"; grep -v " ok$" "$ROOT/download.log" | grep -E "^[0-9:]+ [0-9]+ "
  exit 1
fi
exec bash scripts/run_dreyer2023.sh
