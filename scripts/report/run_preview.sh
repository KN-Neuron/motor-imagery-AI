#!/usr/bin/env bash
# Preview of the new methods on real BCI IV 2a/2b data with classical pipelines only (seconds per run),
# seed 0, for the status report. Not the paper runs: no deep models, no PhysioNet.
#   MNE_DATA=/path/to/bnci bash scripts/report/run_preview.sh        -> results/preview/
set -u
cd "$(dirname "$0")/../.."
[ -n "${MNE_DATA:-}" ] || { echo "set MNE_DATA (BNCI files)"; exit 2; }
OUT="${OUT:-results/preview}"
PY="${PY:-.venv/bin/python}"
CL="csp_lda_k2 ts_lr"
B="--datasets bci_iv_2a bci_iv_2b"
mkdir -p "$OUT"
run() { local name=$1; shift; echo "##### $name $(date +%T)"; $PY scripts/run_unified.py --seeds 0 --out "$OUT/$name" "$@" \
  > "$OUT/$name.log" 2>&1; echo "rc=$? $(date +%T)"; }
# session protocol: EOG ablation at 7-30 Hz and in the wide band, EOG-only control
run session_no_eog --config configs/unified/bipolar3_no_eog.yaml --mode session $B --pipelines $CL
run session_regression_eog --config configs/unified/bipolar3_regression_eog.yaml --mode session $B --pipelines $CL \
  --eog-control
run session_highpass --config configs/unified/bipolar3_highpass.yaml --mode session $B --pipelines $CL
for v in no_eog highpass regression_eog; do
  run "session_wb_$v" --config "configs/unified/bipolar3_wb_$v.yaml" --mode session $B --pipelines $CL
done
# normalization ablation, cross-subject LOSO inside 2a and 2b
run within_bnci_zscore --config configs/unified/bipolar3_highpass.yaml --mode within $B --pipelines $CL \
  --n-outer 0 --min-val-subjects 2
for v in none ea zscore_calib ea_calib; do
  run "within_bnci_norm_$v" --config "configs/unified/bipolar3_norm_$v.yaml" --mode within $B --pipelines $CL \
    --n-outer 0 --min-val-subjects 2
done
# full classification on 2a (22 channels): binary vs 4 classes
run session_2a_binary22 --config configs/unified/common22_regression.yaml --mode session --datasets bci_iv_2a \
  --pipelines csp_lda_k4 ts_lr
run session_2a_4class --config configs/unified/common22_4class.yaml --mode session --datasets bci_iv_2a \
  --pipelines csp_lda ts_lr --eog-control
echo "##### ALL DONE $(date +%T)"
