#!/usr/bin/env bash
# Every post hoc analysis of docs/paper/HYPOTHESES.md (after paper-frozen-v2), in the order they
# were run, from raw data to the executed notebook. Needs the results of the main matrix
# (scripts/run_paper_night.sh -> results/paper): several steps compare against them.
#
#   MNE_DATA=~/data/mne DATA_DIR=~/data/eegmmidb bash scripts/run_post_hoc.sh
#
# Resumable: a step whose output exists is skipped (delete the directory to rerun it); the
# run_*.sh steps skip their own finished runs. STEPS="..." selects steps. Logs in results/post_hoc.
# Stieger2021 session 1 (62 subjects, ~38 GB) is downloaded by MOABB on first use.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
: "${MNE_DATA:?set MNE_DATA}" "${DATA_DIR:?set DATA_DIR (PhysioNet EDF)}"
export MNE_DATA DATA_DIR
LOGS=results/post_hoc
STEPS="${STEPS:-dreyer2023 h1_causal h3_causal ica_eog eog_regression_qc spatial_patterns eeg_time_band stieger2021 class_alternation split_sensitivity notebook}"
mkdir -p "$LOGS"
{ git rev-parse HEAD; git status --porcelain; } > "$LOGS/commit.txt"
$PY -m pip freeze --all > "$LOGS/pip_freeze.txt" 2>&1

step() {   # step <name> <done-file> <command...>
  local name=$1 done=$2; shift 2
  case " $STEPS " in *" $name "*) ;; *) return 0 ;; esac
  if [ -n "$done" ] && [ -e "$done" ]; then echo "skip $name ($done exists)"; return 0; fi
  echo "$(date +%H:%M:%S) start $name"
  if "$@" > "$LOGS/$name.log" 2>&1; then echo "$(date +%H:%M:%S) done $name"
  else echo "$(date +%H:%M:%S) FAILED $name (see $LOGS/$name.log)"; fi
}

step dreyer2023 "" bash scripts/run_dreyer2023.sh
step h1_causal "" bash scripts/run_h1_causal.sh
step h3_causal "" bash scripts/run_h3_causal.sh
step ica_eog "" bash scripts/run_ica_eog.sh
step eog_regression_qc results/eog_regression_qc/summary.csv \
  $PY scripts/eog_regression_qc.py --out results/eog_regression_qc
step spatial_patterns results/spatial_patterns/tests.csv \
  $PY scripts/spatial_patterns.py --data-dir "$DATA_DIR" --out results/spatial_patterns
step eeg_time_band results/eeg_time_band/tests.csv \
  $PY scripts/eeg_time_band.py --data-dir "$DATA_DIR" --out results/eeg_time_band
step stieger2021 results/stieger2021/tests.csv \
  $PY scripts/run_stieger_control.py --out results/stieger2021
step class_alternation results/class_alternation/tests.csv \
  $PY scripts/class_alternation.py --data-dir "$DATA_DIR" --out results/class_alternation
step split_sensitivity results/split_sensitivity/tests.csv \
  $PY scripts/split_sensitivity.py --data-dir "$DATA_DIR" --out results/split_sensitivity
step notebook "" bash -c "cd notebooks && for nb in motor_imagery final_report; do ../$PY -m jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=1800 \$nb.ipynb || exit 1; done"
