#!/usr/bin/env bash
# Dreyer2023 extension (docs/paper/HYPOTHESES.md, plan committed before the data were read).
# Exploratory with respect to paper-frozen-v2; training settings as in scripts/run_paper_night.sh.
#
#   MNE_DATA=~/data/mne bash scripts/run_dreyer2023.sh            # ROOT=results/dreyer2023
#
# Steps (each resumable; a finished step is skipped when its per_subject.csv exists):
#   eog_central / eog_feedback        EOG-only, runs 1-2 -> 3-6, 0-1.25 s / 1.25-4 s (D1-D3)
#   eog_*_loso                        the same across subjects (descriptive: eye side differs A/B)
#   eog_*_all                         all 87 subjects (sensitivity)
#   session_{no_eog,regression_eog}   EEG, runs 1-2 -> 3-6 (D4 and descriptive models)
#   within_{no_eog,regression_eog}    EEG across subjects, N-LNSO 5 folds (descriptive)
#   tests                             scripts/dreyer_tests.py
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/dreyer2023}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PIPES="${PIPES:-csp_lda_k2 ts_lr fbcsp_mu_beta eegnet shallow}"
PY=".venv/bin/python"
: "${MNE_DATA:?set MNE_DATA (MOABB data directory)}"
export MNE_DATA
# 87 subjects minus the 7 the authors flag as noisy (A04, A09, A17, A29, A41, B78, B79)
SUBJ=${SUBJECTS:-$($PY -c "from src.datasets.dreyer import N_SUBJECTS, DREYER_FLAGGED as F
print(' '.join(str(s) for s in range(1, N_SUBJECTS + 1) if s not in F))")}
ALL=${SUBJECTS_ALL:-$(seq -s ' ' 1 87)}
TRAIN="--seeds $SEEDS --epochs $EPOCHS --patience 10 --weight-decay 0.0001 --session-val tail --resume"
mkdir -p "$ROOT/logs"

step() {   # step <name> <command...>
  local name=$1; shift
  if [ -f "$ROOT/$name/per_subject.csv" ]; then echo "skip $name"; return 0; fi
  echo "$(date +%H:%M:%S) start $name"
  if "$@" > "$ROOT/logs/$name.log" 2>&1; then echo "$(date +%H:%M:%S) done $name"
  else echo "$(date +%H:%M:%S) FAILED $name (see $ROOT/logs/$name.log)"; fi
}

eog() {    # eog <name> <tmin> <tmax> <subjects> [--cross-subject]
  local name=$1 t0=$2 t1=$3 subj=$4; shift 4
  # shellcheck disable=SC2086
  step "$name" $PY scripts/run_eog_control.py --datasets dreyer2023 --subjects $subj \
    --tmin "$t0" --tmax "$t1" --out "$ROOT/$name" "$@"
}

eog eog_central 0.0 1.25 "$SUBJ"
eog eog_feedback 1.25 4.0 "$SUBJ"
eog eog_central_loso 0.0 1.25 "$SUBJ" --cross-subject
eog eog_feedback_loso 1.25 4.0 "$SUBJ" --cross-subject
eog eog_central_all 0.0 1.25 "$ALL"
eog eog_feedback_all 1.25 4.0 "$ALL"

for v in no_eog regression_eog; do
  for mode in session within; do
    # shellcheck disable=SC2086
    step "${mode}_$v" $PY scripts/run_unified.py --config "configs/unified/bipolar3_$v.yaml" \
      --mode "$mode" --datasets dreyer2023 --subjects $SUBJ --pipelines $PIPES $TRAIN \
      --out "$ROOT/${mode}_$v"
  done
done

# post hoc (added after the run, docs/paper/HYPOTHESES.md): EOG regression coefficients on the motor
# channels are 2-6 here (0.04-0.3 in 2a/2b), so D4 does not test ocular removal. EOG-only with
# bipolar derivations (no shared reference) and in short windows after the cue (saccade latency).
eog eog_central_bip 0.0 1.25 "$SUBJ" --eog-derivation bipolar
eog eog_feedback_bip 1.25 4.0 "$SUBJ" --eog-derivation bipolar
eog eog_central_bip_loso 0.0 1.25 "$SUBJ" --eog-derivation bipolar --cross-subject
for w in "0.0 0.25" "0.25 0.5" "0.5 0.75" "0.75 1.0" "1.0 1.25" "1.25 1.5" "1.5 2.0" "2.0 3.0" "3.0 4.0"; do
  set -- $w
  eog "eog_bip_t${1}_${2}" "$1" "$2" "$SUBJ" --eog-derivation bipolar
done

# post hoc: the 0-0.25 s window was the best, too early for a saccade to the arrow. Zero-phase
# filtering smears a step backwards in time, so: windows before the cue, and a causal filter.
for w in "-0.5 -0.25" "-0.25 0.0"; do
  set -- $w
  eog "eog_bip_t${1}_${2}" "$1" "$2" "$SUBJ" --eog-derivation bipolar
done
for w in "-0.5 -0.25" "-0.25 0.0" "0.0 0.25" "0.25 0.5" "0.5 0.75" "0.75 1.0" "1.0 1.25" "1.25 1.5" "1.5 2.0" "2.0 3.0" "3.0 4.0"; do
  set -- $w
  eog "eog_bip_causal_t${1}_${2}" "$1" "$2" "$SUBJ" --eog-derivation bipolar --causal
done
eog eog_central_bip_causal 0.0 1.25 "$SUBJ" --eog-derivation bipolar --causal

$PY scripts/dreyer_tests.py --root "$ROOT" --out "$ROOT/tests" | tee "$ROOT/logs/tests.log"
