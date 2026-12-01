#!/usr/bin/env bash
# Paper experiment matrix on PhysioNet + BCI IV 2a/2b through the unified loader (run_unified.py).
# One command (from the repo root):
#   MNE_DATA=/path/to/bnci DATA_DIR=/path/to/eegmmidb nohup bash scripts/run_paper_night.sh > paper_night.log 2>&1 &
#
# Phases (PHASES="..."), in order:
#   session  within subject, train -> test sessions (competition split), EOG ablation at 7-30 Hz
#            (none vs regression) and in the wide band 0.5-30 Hz (none, highpass, regression),
#            EOG-only control
#   within   cross-subject inside each dataset (PhysioNet 5 folds, 2a/2b leave-one-subject-out)
#   cross    train PhysioNet -> test 2a / 2b
#   pooled   all datasets pooled, folds stratified by dataset, with and without a per-subject trial cap
#   eog      EOG-only classifier on its own (scripts/run_eog_control.py)
#   compare  paired tests and tables over the runs above (scripts/compare_unified.py)
#   norm     normalization / alignment ablation (none, Euclidean Alignment, z-score and EA from the
#            first 20 trials only) on within / cross / pooled / session protocols
#   norm_compare  each variant vs the z-score baseline, per protocol and model
#   multiclass  full classification: 2a and PhysioNet 4 classes, PhysioNet -> 2a on 3 shared classes,
#            binary vs full on 2a through ITR and kappa
#   typing   ITR and typing speed with the BrainBoard speller per model (scripts/typing_cost.py)
# Options (env): ROOT=results/paper  SEEDS="0 1 2 3 4"  EPOCHS=50  DEVICE=cuda|mps|cpu  DRY_RUN=1
#                PIPES="csp_lda_k2 ts_lr eegnet shallow" (3-channel runs)
#                PIPES22="csp_lda_k4 ts_lr eegnet shallow"  PIPES4="csp_lda ts_lr eegnet shallow" (4 classes)
#                SMOKE=1: the whole matrix on subjects 1-7 of every dataset, seed 0, 1 epoch, into
#                results/paper_smoke; run it first on a new machine (minutes), then read the timings.
#                SKIP_PREFLIGHT=1: do not check versions and data before starting.
# Output: $ROOT/<run>/ (per_subject, per_trial, summary, run_meta, run.log), $ROOT/logs/<step>.log,
#         $ROOT/status.tsv (step, start, end, exit code), $ROOT/env/ (git, pip freeze), $ROOT/compare_*/
# Interrupted? Run the same command again: every run uses --resume, finished (pipeline, dataset) parts
# are loaded from $ROOT/<run>/parts. Epoch caches live in cache/unified (keyed by preprocessing code).
cd "$(dirname "$0")/.."
SUBJ=""
EOG_SUBJ=""
if [ -n "$SMOKE" ]; then
  ROOT="${ROOT:-results/paper_smoke}"
  SEEDS="${SEEDS:-0}"
  EPOCHS="${EPOCHS:-1}"
  SUBJ="--subjects 1 2 3 4 5 6 7"
  EOG_SUBJ="--subjects 1 2 3"
fi
ROOT="${ROOT:-results/paper}"
PHASES="${PHASES:-session within cross pooled eog compare norm norm_compare multiclass typing}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PIPES="${PIPES:-csp_lda_k2 ts_lr eegnet shallow}"
PIPES22="${PIPES22:-csp_lda_k4 ts_lr eegnet shallow}"
PIPES4="${PIPES4:-csp_lda ts_lr eegnet shallow}"
PIPES_NORM="${PIPES_NORM:-csp_lda_k2 ts_lr eegnet}"
NORM_VARIANTS="${NORM_VARIANTS:-none ea zscore_calib ea_calib}"
DD=${DATA_DIR:+--data-dir "$DATA_DIR"}
DEV=${DEVICE:+--device "$DEVICE"}
BNCI="bci_iv_2a bci_iv_2b"

run() {  # run <step-name> <command...>: logged, timed, never stops the whole matrix
  local name=$1; shift
  if [ -n "$DRY_RUN" ]; then echo "$*"; return; fi
  echo "##### $name  $(date '+%F %T')"
  local t0; t0=$(date '+%F %T')
  "$@" 2>&1 | tee "$ROOT/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  printf '%s\t%s\t%s\t%s\n' "$name" "$t0" "$(date '+%F %T')" "$rc" >> "$ROOT/status.tsv"
  [ "$rc" -eq 0 ] || echo "##### $name FAILED (exit $rc, continuing)"
}

unified() {  # unified <run-name> <config-name> <run_unified args...>
  local name=$1 cfg=$2; shift 2
  # shellcheck disable=SC2086
  run "$name" python scripts/run_unified.py --config "configs/unified/$cfg.yaml" --seeds $SEEDS \
    --epochs "$EPOCHS" --resume --out "$ROOT/$name" $DD $DEV $SUBJ "$@"
}

if [ -z "$DRY_RUN" ]; then
  mkdir -p "$ROOT/logs" "$ROOT/env"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  [ -n "$MNE_DATA" ] || echo "##### WARNING: MNE_DATA is not set, BNCI files go to the MOABB default location"
  if [ -z "$SKIP_PREFLIGHT" ]; then   # wrong package versions or missing data: stop now, not at 3 a.m.
    # shellcheck disable=SC2086
    python scripts/fetch_data.py --check $DD || { echo "##### PREFLIGHT FAILED (see above)"; exit 1; }
  fi
  { git rev-parse HEAD; git status --porcelain; } > "$ROOT/env/git.txt"
  python -m pip freeze --all > "$ROOT/env/pip_freeze.txt" 2>&1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), \
'mps', torch.backends.mps.is_available())" | tee "$ROOT/env/torch.txt"
fi

for phase in $PHASES; do
  case $phase in
    session)
      # shellcheck disable=SC2086
      unified session_bipolar3_regression_eog bipolar3_regression_eog --mode session --datasets $BNCI \
        --pipelines $PIPES --eog-control
      # shellcheck disable=SC2086
      unified session_bipolar3_no_eog bipolar3_no_eog --mode session --datasets $BNCI --pipelines $PIPES
      # EOG ablation in the wide band (0.5-30 Hz), where ocular activity is still in the EEG; at 7-30 Hz
      # the highpass method equals none (configs/unified/bipolar3_highpass.yaml), so it is not run there
      for v in no_eog highpass regression_eog; do
        # shellcheck disable=SC2086
        unified "session_bipolar3_wb_$v" "bipolar3_wb_$v" --mode session --datasets $BNCI --pipelines $PIPES
      done
      # shellcheck disable=SC2086
      unified session_common22_regression common22_regression --mode session --datasets bci_iv_2a \
        --pipelines $PIPES22 ;;
    within)
      # shellcheck disable=SC2086
      unified within_bipolar3_highpass_physionet bipolar3_highpass --mode within --datasets physionet \
        --pipelines $PIPES --n-outer 5
      for cfg in bipolar3_highpass bipolar3_regression_eog; do
        # shellcheck disable=SC2086
        unified "within_${cfg}_bnci" "$cfg" --mode within --datasets $BNCI --pipelines $PIPES \
          --n-outer 0 --min-val-subjects 2
      done ;;
    cross)
      for t in bci_iv_2a bci_iv_2b; do
        # shellcheck disable=SC2086
        unified "cross_physionet_to_$t" bipolar3_highpass --mode cross --datasets physionet "$t" \
          --train-dataset physionet --test-dataset "$t" --pipelines $PIPES --min-val-subjects 5
      done ;;
    pooled)
      # shellcheck disable=SC2086
      unified pooled_stratified bipolar3_highpass --mode pooled --stratify --datasets physionet $BNCI \
        --pipelines $PIPES --min-val-subjects 5
      # shellcheck disable=SC2086
      unified pooled_stratified_cap45 bipolar3_highpass --mode pooled --stratify --datasets physionet $BNCI \
        --pipelines $PIPES --min-val-subjects 5 --train-trials-per-subject 45 ;;
    eog)
      # shellcheck disable=SC2086
      run eog_control python scripts/run_eog_control.py --out "$ROOT/eog_control" $EOG_SUBJ ;;
    compare)
      # one comparison per model: EOG variants (7-30 Hz and wideband) against "none" in the same band
      for p in $PIPES; do
        run "compare_session_$p" python scripts/compare_unified.py \
          --runs "reg=$ROOT/session_bipolar3_regression_eog" "none=$ROOT/session_bipolar3_no_eog" \
                 "eog=$ROOT/eog_control" --pipelines "$p" eog_only_lr \
          --reference "none:$p" --out "$ROOT/compare_session_$p"
        run "compare_session_wb_$p" python scripts/compare_unified.py \
          --runs "wbnone=$ROOT/session_bipolar3_wb_no_eog" "wbhp=$ROOT/session_bipolar3_wb_highpass" \
                 "wbreg=$ROOT/session_bipolar3_wb_regression_eog" --pipelines "$p" \
          --reference "wbnone:$p" --out "$ROOT/compare_session_wb_$p"
        # band effect: does the wide band (with eye activity) beat 7-30 Hz, with and without regression?
        run "compare_band_$p" python scripts/compare_unified.py \
          --runs "none=$ROOT/session_bipolar3_no_eog" "wbnone=$ROOT/session_bipolar3_wb_no_eog" \
                 "reg=$ROOT/session_bipolar3_regression_eog" \
                 "wbreg=$ROOT/session_bipolar3_wb_regression_eog" --pipelines "$p" \
          --reference "none:$p" --out "$ROOT/compare_band_$p"
      done
      run compare_within_bnci python scripts/compare_unified.py \
        --runs "hp=$ROOT/within_bipolar3_highpass_bnci" "reg=$ROOT/within_bipolar3_regression_eog_bnci" \
        --out "$ROOT/compare_within_bnci" ;;
    norm)
      # normalization / alignment ablation on the cross-subject protocols (+ session); the z-score
      # baselines are the bipolar3_highpass runs of the within / cross / pooled phases
      # shellcheck disable=SC2086
      unified session_bipolar3_highpass bipolar3_highpass --mode session --datasets $BNCI \
        --pipelines $PIPES_NORM
      for v in $NORM_VARIANTS; do
        cfg="bipolar3_norm_$v"
        # shellcheck disable=SC2086
        unified "norm_${v}_within_physionet" "$cfg" --mode within --datasets physionet \
          --pipelines $PIPES_NORM --n-outer 5
        # shellcheck disable=SC2086
        unified "norm_${v}_within_bnci" "$cfg" --mode within --datasets $BNCI --pipelines $PIPES_NORM \
          --n-outer 0 --min-val-subjects 2
        # shellcheck disable=SC2086
        unified "norm_${v}_cross_physionet_to_bci_iv_2a" "$cfg" --mode cross --datasets physionet bci_iv_2a \
          --train-dataset physionet --test-dataset bci_iv_2a --pipelines $PIPES_NORM --min-val-subjects 5
        # shellcheck disable=SC2086
        unified "norm_${v}_pooled_stratified" "$cfg" --mode pooled --stratify \
          --datasets physionet $BNCI --pipelines $PIPES_NORM --min-val-subjects 5
        # shellcheck disable=SC2086
        unified "norm_${v}_session" "$cfg" --mode session --datasets $BNCI --pipelines $PIPES_NORM
      done ;;
    norm_compare)
      # per protocol and model: every normalization against the z-score baseline (label zscore)
      for proto in within_physionet within_bnci cross_physionet_to_bci_iv_2a pooled_stratified session; do
        case $proto in
          within_physionet) base=within_bipolar3_highpass_physionet ;;
          within_bnci) base=within_bipolar3_highpass_bnci ;;
          session) base=session_bipolar3_highpass ;;
          *) base=$proto ;;
        esac
        runs=("zscore=$ROOT/$base")
        for v in $NORM_VARIANTS; do runs+=("$v=$ROOT/norm_${v}_$proto"); done
        for p in $PIPES_NORM; do
          run "compare_norm_${proto}_$p" python scripts/compare_unified.py --runs "${runs[@]}" \
            --pipelines "$p" --reference "zscore:$p" --out "$ROOT/compare_norm_${proto}_$p"
        done
      done ;;
    multiclass)
      # full classification next to the binary one: 2a 4 classes, PhysioNet 4 classes, transfer on
      # the 3 shared classes (left, right, feet); compare against binary via ITR and kappa
      # shellcheck disable=SC2086
      unified session_common22_4class common22_4class --mode session --datasets bci_iv_2a \
        --pipelines $PIPES4 --eog-control
      # shellcheck disable=SC2086
      unified within_common22_4class_bci_iv_2a common22_4class --mode within --datasets bci_iv_2a \
        --pipelines $PIPES4 --n-outer 0 --min-val-subjects 2
      # shellcheck disable=SC2086
      unified within_common22_4class_physionet common22_4class --mode within --datasets physionet \
        --pipelines $PIPES4 --n-outer 5
      # shellcheck disable=SC2086
      unified cross_physionet_to_bci_iv_2a_3class common22_3class --mode cross \
        --datasets physionet bci_iv_2a --train-dataset physionet --test-dataset bci_iv_2a \
        --pipelines $PIPES4 --min-val-subjects 5
      run compare_binary_vs_full_2a python scripts/compare_unified.py \
        --runs "bin=$ROOT/session_common22_regression" "full=$ROOT/session_common22_4class" \
        --out "$ROOT/compare_binary_vs_full_2a" ;;
    typing)
      # offline accuracy -> ITR and typing speed with the BrainBoard speller, per model
      for p in $PIPES; do
        run "typing_$p" python scripts/typing_cost.py \
          --runs "none=$ROOT/session_bipolar3_no_eog" "reg=$ROOT/session_bipolar3_regression_eog" \
                 "wbnone=$ROOT/session_bipolar3_wb_no_eog" "wbreg=$ROOT/session_bipolar3_wb_regression_eog" \
          --pipelines "$p" --out "$ROOT/typing_$p"
      done ;;
    *) echo "unknown phase: $phase" >&2 ;;
  esac
done
echo "##### ALL DONE $(date '+%F %T')"
if [ -z "$DRY_RUN" ] && [ -f "$ROOT/status.tsv" ]; then
  python - "$ROOT/status.tsv" "${SMOKE:+smoke}" <<'PY'
import sys
import pandas as pd
s = pd.read_csv(sys.argv[1], sep="\t", names=["step", "start", "end", "rc"])
s["minutes"] = (pd.to_datetime(s.end) - pd.to_datetime(s.start)).dt.total_seconds() / 60
print(s[["step", "minutes", "rc"]].round(1).to_string(index=False))
print(f"total {s.minutes.sum():.0f} min, failed steps: {list(s.step[s.rc != 0]) or 'none'}")
if len(sys.argv) > 2 and sys.argv[2] == "smoke":
    print("smoke = 7 subjects, 1 seed, 1 epoch; the full run has all subjects (PhysioNet ~106),"
          " 5 seeds and 50 epochs: deep models scale roughly with subjects x seeds x epochs")
PY
fi
