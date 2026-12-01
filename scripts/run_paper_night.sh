#!/usr/bin/env bash
# Paper experiment matrix on PhysioNet + BCI IV 2a/2b through the unified loader (run_unified.py).
# One command (from the repo root):
#   MNE_DATA=/path/to/bnci DATA_DIR=/path/to/eegmmidb nohup bash scripts/run_paper_night.sh > paper_night.log 2>&1 &
#
# Phases (PHASES="..."), in order:
#   session  within subject, train -> test sessions (competition split), EOG ablation + EOG-only control
#   within   cross-subject inside each dataset (PhysioNet 5 folds, 2a/2b leave-one-subject-out)
#   cross    train PhysioNet -> test 2a / 2b
#   pooled   all datasets pooled, folds stratified by dataset, with and without a per-subject trial cap
#   eog      EOG-only classifier on its own (scripts/run_eog_control.py)
#   compare  paired tests and tables over the runs above (scripts/compare_unified.py)
# Options (env): ROOT=results/paper  SEEDS="0 1 2 3 4"  EPOCHS=50  DEVICE=cuda|mps|cpu  DRY_RUN=1
#                PIPES="csp_lda_k2 ts_lr eegnet shallow" (3-channel runs)  PIPES22="csp_lda_k4 ts_lr eegnet shallow"
# Output: $ROOT/<run>/ (per_subject, per_trial, summary, run_meta, run.log), $ROOT/logs/<step>.log,
#         $ROOT/status.tsv (step, start, end, exit code), $ROOT/env/ (git, pip freeze), $ROOT/compare_*/
# Interrupted? Run the same command again: every run uses --resume, finished (pipeline, dataset) parts
# are loaded from $ROOT/<run>/parts. Epoch caches live in cache/unified (keyed by preprocessing code).
cd "$(dirname "$0")/.."
ROOT="${ROOT:-results/paper}"
PHASES="${PHASES:-session within cross pooled eog compare}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PIPES="${PIPES:-csp_lda_k2 ts_lr eegnet shallow}"
PIPES22="${PIPES22:-csp_lda_k4 ts_lr eegnet shallow}"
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
    --epochs "$EPOCHS" --resume --out "$ROOT/$name" $DD $DEV "$@"
}

if [ -z "$DRY_RUN" ]; then
  mkdir -p "$ROOT/logs" "$ROOT/env"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  [ -n "$MNE_DATA" ] || echo "##### WARNING: MNE_DATA is not set, BNCI files go to the MOABB default location"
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
      for cfg in bipolar3_no_eog bipolar3_highpass; do
        # shellcheck disable=SC2086
        unified "session_$cfg" "$cfg" --mode session --datasets $BNCI --pipelines $PIPES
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
      run eog_control python scripts/run_eog_control.py --out "$ROOT/eog_control" ;;
    compare)
      run compare_session python scripts/compare_unified.py \
        --runs "reg=$ROOT/session_bipolar3_regression_eog" "none=$ROOT/session_bipolar3_no_eog" \
               "hp=$ROOT/session_bipolar3_highpass" "eog=$ROOT/eog_control" \
        --reference reg:csp_lda_k2 --out "$ROOT/compare_session"
      run compare_within_bnci python scripts/compare_unified.py \
        --runs "hp=$ROOT/within_bipolar3_highpass_bnci" "reg=$ROOT/within_bipolar3_regression_eog_bnci" \
        --out "$ROOT/compare_within_bnci" ;;
    *) echo "unknown phase: $phase" >&2 ;;
  esac
done
echo "##### ALL DONE $(date '+%F %T')"
