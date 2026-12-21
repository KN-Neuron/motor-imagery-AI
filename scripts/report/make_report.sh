#!/usr/bin/env bash
# Status report PDF: comparisons on existing results -> figures and tables -> PDF. No training.
#   bash scripts/report/make_report.sh [output.pdf]
# Optional first: MNE_DATA=/path/to/bnci bash scripts/report/run_preview.sh   (results/preview, minutes)
# Env: REPORT_DIR (work dir, default results/report), PY (project python, default .venv/bin/python),
#      REPORT_PY (python with reportlab + pandas + pyyaml, default python3), REPORT_N_TESTS (shown in the text).
# Sections whose input is missing (e.g. no results/preview) are skipped or marked in the PDF.
set -u
cd "$(dirname "$0")/../.."
export REPORT_DIR="${REPORT_DIR:-results/report}"
PY="${PY:-.venv/bin/python}"
REPORT_PY="${REPORT_PY:-python3}"
OUT="${1:-$REPORT_DIR/raport_stanu_$(date +%F).pdf}"
W="$REPORT_DIR"
mkdir -p "$W"
cmp() { $PY scripts/compare_unified.py "$@" > /dev/null 2>&1 || echo "compare failed: $*"; }

U=results/unified
if [ -d "$U/within_bipolar3_highpass" ]; then
  cmp --runs "hp=$U/within_bipolar3_highpass" --reference hp:csp_lda --out "$W/cmp_within_hp"
fi
if [ -d "$U/within_bci_iv_regression_eog_eegnet30" ] && [ -d "$U/within_bci_iv_no_eog_eegnet30" ]; then
  cmp --runs "reg=$U/within_bci_iv_regression_eog_eegnet30" "none=$U/within_bci_iv_no_eog_eegnet30" \
    --reference none:eegnet --out "$W/cmp_eegnet_eog"
  $PY scripts/typing_cost.py --runs "hp=$U/within_bipolar3_highpass" "reg=$U/within_bci_iv_regression_eog_eegnet30" \
    "none=$U/within_bci_iv_no_eog_eegnet30" --out "$W/typing" > /dev/null 2>&1 || echo "typing_cost failed"
fi
P=results/preview
if [ -d "$P/session_no_eog" ]; then
  for p in csp_lda_k2 ts_lr; do
    cmp --runs "none=$P/session_no_eog" "hp=$P/session_highpass" "reg=$P/session_regression_eog" --pipelines "$p" \
      --reference "none:$p" --out "$W/pv_sess_$p" --no-figures
    cmp --runs "wbnone=$P/session_wb_no_eog" "wbhp=$P/session_wb_highpass" "wbreg=$P/session_wb_regression_eog" \
      --pipelines "$p" --reference "wbnone:$p" --out "$W/pv_wb_$p" --no-figures
    cmp --runs "zscore=$P/within_bnci_zscore" "none=$P/within_bnci_norm_none" "ea=$P/within_bnci_norm_ea" \
      "zcal=$P/within_bnci_norm_zscore_calib" "eacal=$P/within_bnci_norm_ea_calib" --pipelines "$p" \
      --reference "zscore:$p" --out "$W/pv_norm_$p" --no-figures
  done
fi
$PY scripts/report/figures.py > "$W/figures.log" 2>&1 || { echo "figures failed, see $W/figures.log"; exit 1; }
$REPORT_PY scripts/report/build_pdf.py "$OUT" || exit 1
echo "report: $OUT"
