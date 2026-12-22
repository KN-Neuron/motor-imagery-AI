#!/usr/bin/env bash
# Supervise scripts/run_paper_night.sh: start it, check it every CHECK_MIN minutes and start it again
# (every run resumes from its finished parts and (fold, seed) units) when
#   * it died before printing "ALL DONE" (killed, out of memory, Python crash, ...), or
#   * nothing under ROOT changed for STALL_MIN minutes (hung; the whole process tree is killed).
# Gives up after MAX_RESTARTS restarts, and at once on errors a restart cannot fix (configuration not
# frozen, MNE_DATA not set, preflight failed). Same environment variables as the night script.
#
#   MNE_DATA=... DATA_DIR=... JOBS=4 nohup bash scripts/night_watchdog.sh > paper_watchdog.log 2>&1 &
#
# Output: ROOT/night_attempt<N>.log (the night script's output per attempt), ROOT/watchdog.log,
# ROOT/watchdog.pid and ROOT/night.pid; stop everything with: bash scripts/night_watchdog.sh stop
cd "$(dirname "$0")/.." || exit 1
ROOT="${ROOT:-results/paper}"
export ROOT
CHECK_MIN="${CHECK_MIN:-5}"
STALL_MIN="${STALL_MIN:-240}"
MAX_RESTARTS="${MAX_RESTARTS:-5}"
mkdir -p "$ROOT"
WLOG="$ROOT/watchdog.log"

say() { echo "#### watchdog $(date '+%F %T')  $*" | tee -a "$WLOG"; }

descendants() {  # all descendant pids of $1 (children first found, then theirs)
  local c
  for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do
    echo "$c"
    descendants "$c"
  done
}

orphans() {  # steps of this ROOT still running without the night script (queue steps run in own sessions)
  pgrep -f -- "--out $ROOT/" 2>/dev/null
  pgrep -f -- "--root $ROOT( |$)" 2>/dev/null
}

kill_all() {  # the night script, its whole tree and any orphaned step of this ROOT
  local pid=$1 pids
  pids="$( [ -n "$pid" ] && { echo "$pid"; descendants "$pid"; }; orphans)"
  pids=$(echo "$pids" | sort -u | grep -v -x -e "$$" -e '')
  [ -z "$pids" ] && return
  say "stopping pids: $(echo "$pids" | tr '\n' ' ')"
  kill $pids 2>/dev/null
  sleep 20
  kill -9 $pids 2>/dev/null
}

if [ "$1" = stop ]; then
  wp=$(cat "$ROOT/watchdog.pid" 2>/dev/null)
  [ -n "$wp" ] && kill "$wp" 2>/dev/null
  kill_all "$(cat "$ROOT/night.pid" 2>/dev/null)"
  say "stopped by hand"
  exit 0
fi

if [ -f "$ROOT/watchdog.pid" ] && kill -0 "$(cat "$ROOT/watchdog.pid")" 2>/dev/null; then
  echo "a watchdog for $ROOT is already running (pid $(cat "$ROOT/watchdog.pid"))"
  exit 1
fi
echo $$ > "$ROOT/watchdog.pid"
trap 'say "watchdog terminated (the night run keeps going unsupervised)"; exit 143' TERM INT

restarts=0
attempt=$(ls "$ROOT"/night_attempt*.log 2>/dev/null | wc -l)
while :; do
  attempt=$((attempt + 1))
  log="$ROOT/night_attempt$attempt.log"
  kill_all ""   # leftovers of an earlier attempt would write the same files
  say "attempt $attempt starts, log $log"
  bash scripts/run_paper_night.sh > "$log" 2>&1 &
  pid=$!
  echo "$pid" > "$ROOT/night.pid"
  while kill -0 "$pid" 2>/dev/null; do
    for _ in $(seq "$((CHECK_MIN * 6))"); do   # sleep CHECK_MIN minutes, but notice the end at once
      kill -0 "$pid" 2>/dev/null || break 2
      sleep 10
    done
    if [ -z "$(find "$ROOT" -type f -mmin "-$STALL_MIN" -not -name watchdog.log -print -quit)" ]; then
      say "no file under $ROOT changed for $STALL_MIN min: hung, restarting"
      kill_all "$pid"
      break
    fi
  done
  wait "$pid" 2>/dev/null
  rc=$?
  if grep -q '^##### ALL DONE' "$log"; then
    say "attempt $attempt finished (exit $rc)"
    tail -n 3 "$log" | tee -a "$WLOG"
    break
  fi
  if grep -q -E 'configuration not frozen|MNE_DATA is not set|PREFLIGHT FAILED' "$log"; then
    say "attempt $attempt stopped on a setup error a restart cannot fix:"
    grep -E '^#####' "$log" | tail -n 5 | tee -a "$WLOG"
    break
  fi
  restarts=$((restarts + 1))
  if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
    say "attempt $attempt died (exit $rc); $MAX_RESTARTS restarts used, giving up"
    break
  fi
  say "attempt $attempt died (exit $rc) before ALL DONE; restart $restarts/$MAX_RESTARTS in 1 min"
  tail -n 5 "$log" | tee -a "$WLOG"
  sleep 60
done
rm -f "$ROOT/watchdog.pid"
