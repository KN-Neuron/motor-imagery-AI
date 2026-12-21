#!/usr/bin/env bash
# Post hoc (docs/paper/HYPOTHESES.md): the EOG-only control of H1 with a causal (minimum-phase)
# band-pass, and its time course after the cue. The default zero-phase 0.5-30 Hz filter has a
# 6.6 s kernel, so the 0.5-4 s window also sees the saccade of 0-0.5 s.
#
#   MNE_DATA=~/data/mne bash scripts/run_h1_causal.sh            # ROOT=results/h1_causal
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/h1_causal}"
PY=".venv/bin/python"
: "${MNE_DATA:?set MNE_DATA}"
export MNE_DATA
mkdir -p "$ROOT/logs"

eog() {    # eog <name> <tmin> <tmax> [args...]
  local name=$1 t0=$2 t1=$3; shift 3
  if [ -f "$ROOT/$name/per_subject.csv" ]; then echo "skip $name"; return 0; fi
  if $PY scripts/run_eog_control.py --tmin "$t0" --tmax "$t1" --out "$ROOT/$name" "$@" \
       > "$ROOT/logs/$name.log" 2>&1
  then echo "$(date +%H:%M:%S) done $name"; else echo "$(date +%H:%M:%S) FAILED $name"; fi
}

# H1 as planned (LOSO, 0.5-30 Hz, 0.5-4 s), causal filter; same run name, so confirmatory_tests.py
# computes the H1 rows from it
eog eog_control_loso 0.5 4.0 --cross-subject --causal
for w in "-0.5 -0.25" "-0.25 0.0" "0.0 0.25" "0.25 0.5" "0.5 0.75" "0.75 1.0" "1.0 1.5" "1.5 2.0" "2.0 3.0" "3.0 4.0"; do
  set -- $w
  eog "eog_loso_causal_t${1}_${2}" "$1" "$2" --cross-subject --causal
  eog "eog_loso_zero_t${1}_${2}" "$1" "$2" --cross-subject
done
$PY scripts/confirmatory_tests.py --root "$ROOT" --out "$ROOT/confirmatory" | tee "$ROOT/logs/confirm.log"
