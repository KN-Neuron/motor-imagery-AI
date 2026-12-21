#!/usr/bin/env bash
# Post hoc (docs/paper/HYPOTHESES.md): ICA as a second ocular-removal method, session protocol,
# BCI IV 2a (baseline results/paper/session_bipolar3_no_eog) and Dreyer2023 (baseline
# results/dreyer2023/session_no_eog). Training as in scripts/run_paper_night.sh.
#
#   MNE_DATA=~/data/mne bash scripts/run_ica_eog.sh               # ROOT=results/ica_eog
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/ica_eog}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PIPES="${PIPES:-csp_lda_k2 ts_lr fbcsp_mu_beta eegnet shallow}"
PY=".venv/bin/python"
: "${MNE_DATA:?set MNE_DATA}"
export MNE_DATA
DREYER=$($PY -c "from src.datasets.dreyer import N_SUBJECTS, DREYER_FLAGGED as F
print(' '.join(str(s) for s in range(1, N_SUBJECTS + 1) if s not in F))")
TRAIN="--seeds $SEEDS --epochs $EPOCHS --patience 10 --weight-decay 0.0001 --session-val tail --resume"
mkdir -p "$ROOT/logs"
run() {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$ROOT/$name/per_subject.csv" ]; then echo "skip $name"; return 0; fi
  echo "$(date +%H:%M:%S) start $name"
  # shellcheck disable=SC2086
  if $PY scripts/run_unified.py --config configs/unified/bipolar3_ica_eog.yaml --mode session \
       --pipelines $PIPES $TRAIN --out "$ROOT/$name" "$@" > "$ROOT/logs/$name.log" 2>&1
  then echo "$(date +%H:%M:%S) done $name"; else echo "$(date +%H:%M:%S) FAILED $name"; fi
}
run session_ica_bci_iv_2a --datasets bci_iv_2a
# shellcheck disable=SC2086
run session_ica_dreyer2023 --datasets dreyer2023 --subjects $DREYER
for p in $PIPES; do
  $PY scripts/compare_unified.py --runs "none=results/paper/session_bipolar3_no_eog" \
    "ica=$ROOT/session_ica_bci_iv_2a" --pipelines "$p" --reference "none:$p" \
    --out "$ROOT/compare_bci_iv_2a_$p" --no-figures > /dev/null 2>&1
  $PY scripts/compare_unified.py --runs "none=results/dreyer2023/session_no_eog" \
    "ica=$ROOT/session_ica_dreyer2023" --pipelines "$p" --reference "none:$p" \
    --out "$ROOT/compare_dreyer2023_$p" --no-figures > /dev/null 2>&1
done
echo "$(date +%H:%M:%S) compare done"
