#!/usr/bin/env bash
# Post hoc (docs/paper/HYPOTHESES.md, Dreyer2023 section): H3 again with a causal (minimum-phase)
# band-pass. The zero-phase 7-30 Hz filter (kernel 1.65 s) can carry the cue saccade into the
# 0.5-4 s window, so dropping 0-0.5 s may not remove it. Same runs, models and training as
# scripts/run_paper_night.sh (phases within and window), then scripts/confirmatory_tests.py
# (only the H3 row; the other hypotheses are reported "missing" here).
#
#   MNE_DATA=~/data/mne DATA_DIR=~/data/eegmmidb bash scripts/run_h3_causal.sh   # ROOT=results/h3_causal
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/h3_causal}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PIPES="${PIPES:-csp_lda_k2 ts_lr fbcsp_mu_beta eegnet shallow}"
PY=".venv/bin/python"
: "${MNE_DATA:?set MNE_DATA}" "${DATA_DIR:?set DATA_DIR (PhysioNet EDF)}"
export MNE_DATA
TRAIN="--seeds $SEEDS --epochs $EPOCHS --patience 10 --weight-decay 0.0001 --resume"
mkdir -p "$ROOT/logs"

unified() {   # unified <run-name> <config> <args...>
  local name=$1 cfg=$2; shift 2
  if [ -f "$ROOT/$name/per_subject.csv" ]; then echo "skip $name"; return 0; fi
  echo "$(date +%H:%M:%S) start $name"
  # shellcheck disable=SC2086
  if $PY scripts/run_unified.py --config "configs/unified/$cfg.yaml" $TRAIN --data-dir "$DATA_DIR" \
       --pipelines $PIPES --out "$ROOT/$name" "$@" > "$ROOT/logs/$name.log" 2>&1
  then echo "$(date +%H:%M:%S) done $name"; else echo "$(date +%H:%M:%S) FAILED $name"; fi
}

unified within_bipolar3_highpass_physionet bipolar3_highpass_causal --mode within --datasets physionet --n-outer 5
unified window0_within_physionet bipolar3_window0_causal --mode within --datasets physionet --n-outer 5
unified within_bipolar3_highpass_bnci bipolar3_highpass_causal --mode within \
  --datasets bci_iv_2a bci_iv_2b --n-outer 0 --min-val-subjects 2
unified window0_within_bnci bipolar3_window0_causal --mode within \
  --datasets bci_iv_2a bci_iv_2b --n-outer 0 --min-val-subjects 2
$PY scripts/confirmatory_tests.py --root "$ROOT" --out "$ROOT/confirmatory" | tee "$ROOT/logs/confirm.log"
