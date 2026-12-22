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
#   exclusions  PhysioNet subject-exclusion sensitivity (none / extended vs koellod2023), classical
#            models only (PIPES_EXCL), within PhysioNet, descriptive comparison
#   cross    train PhysioNet -> test 2a / 2b
#   pooled   all datasets pooled, folds stratified by dataset, with and without a per-subject trial cap
#   eog      EOG-only classifier on its own (scripts/run_eog_control.py): 0.5-30 and 7-30 Hz, each within
#            subject (sessions) and cross-subject (LOSO)
#   handsfeet  natural control in PhysioNet: eye proxy on left/right vs hands/feet runs
#            (scripts/run_hands_feet_control.py, CPU, needs DATA_DIR with runs 4/6/8/10/12/14)
#   compare  paired tests and tables over the runs above (scripts/compare_unified.py)
#   residual  does the EEG model predict the class beyond the EOG-only prediction? trial-level
#            likelihood-ratio test per subject on the session runs (scripts/eog_residual_test.py,
#            binary 2a/2b, descriptive)
#   norm     normalization / alignment ablation (none, Euclidean Alignment, z-score and EA from the
#            first 20 trials only) on within / cross / pooled / session protocols
#   norm_compare  each variant vs the z-score baseline, per protocol and model
#   multiclass  full classification: 2a and PhysioNet 4 classes, PhysioNet -> 2a on 3 shared classes,
#            binary vs full on 2a through ITR and kappa
#   typing   ITR and typing speed with the BrainBoard speller per model (scripts/typing_cost.py)
#   smr      resting-state SMR predictor (PhysioNet R01) vs per-subject accuracy (descriptive)
#   window   window ablation: 0-4 s vs 0.5-4 s after the cue (lateral visual cue in PhysioNet,
#            central cue in 2a/2b) on within PhysioNet, LOSO 2a/2b and session 2a/2b
#   window_compare  each window0 run vs its 0.5-4 s baseline, per protocol and model
#   null     null control: session, within (PhysioNet, 2a/2b LOSO) and pooled with permuted training
#            labels (PIPES_NULL), chance accuracy expected; scripts/null_control_report.py
#   collect  last: everything under ROOT into ROOT/all_results.sqlite and ROOT/INDEX.md
#   confirm  the four confirmatory hypotheses, Holm over the family (scripts/confirmatory_tests.py,
#            docs/paper/HYPOTHESES.md); all other comparisons are descriptive
#   equivalence  post hoc: TOST (±2 pp), minimal detectable effects of the confirmatory tests and one
#            pooled effect per preprocessing decision (scripts/equivalence_tests.py)
# Options (env): ROOT=results/paper  SEEDS="0 1 2 3 4"  EPOCHS=50  DEVICE=cuda|mps|cpu  DRY_RUN=1
#                PIPES="csp_lda_k2 ts_lr eegnet shallow" (3-channel runs)
#                PIPES22="csp_lda_k4 ts_lr eegnet shallow"  PIPES4="csp_lda ts_lr eegnet shallow" (4 classes)
#                SMOKE=1: the whole matrix on subjects 1-7 of every dataset, seed 0, 1 epoch, into
#                results/paper_smoke; run it first on a new machine (minutes), then read the timings.
#                SKIP_PREFLIGHT=1: do not check versions and data before starting.
#                PROFILE=lean: seeds 0-2, no Shallow, normalization ablation with classical models plus
#                EEGNet only in LOSO 2a/2b (about a quarter of the full cost).
#                DETERMINISTIC=1: reproducible GPU training (cuDNN/cuBLAS deterministic, slower).
#                ALLOW_UNFROZEN=1: run the full matrix although HEAD has no paper-frozen-* tag or the
#                code is modified (the default refuses: the configuration is frozen before confirmatory runs,
#                README "Reproduce"); SMOKE and DRY_RUN never need the tag.
#                PATIENCE=10 (early stopping), WEIGHT_DECAY=1e-4 (L2) for deep models; empty = off.
#                JOBS=N: run the training steps N at a time (one GPU is shared; see scripts/run_queue.py);
#                data are cached first (PREP_JOBS=4 settings at a time), comparisons run after all
#                training steps. Failed training steps get RETRIES=1 more attempt alone, at the end;
#                STEP_TIMEOUT=<minutes> kills a hung step; THREADS=<n> CPU threads per job (default
#                CPU count / JOBS); TIMINGS=<status.tsv> (default results/paper_smoke/status.tsv) starts
#                the longest steps first.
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
if [ "${PROFILE:-full}" = lean ]; then
  SEEDS="${SEEDS:-0 1 2}"
  PIPES="${PIPES:-csp_lda_k2 ts_lr fbcsp_mu_beta eegnet}"
  PIPES22="${PIPES22:-csp_lda_k4 ts_lr fbcsp_mu_beta eegnet}"
  PIPES4="${PIPES4:-csp_lda ts_lr fbcsp_mu_beta eegnet}"
  PIPES_NORM="${PIPES_NORM:-csp_lda_k2 ts_lr}"
  NORM_DL="${NORM_DL-eegnet}"            # deep model of the normalization ablation, LOSO 2a/2b only
fi
ROOT="${ROOT:-results/paper}"
PHASES="${PHASES:-session within exclusions cross pooled eog handsfeet smr compare residual norm norm_compare window window_compare multiclass typing null confirm equivalence collect}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-50}"
PATIENCE="${PATIENCE-10}"
WEIGHT_DECAY="${WEIGHT_DECAY-0.0001}"
# fbcsp_mu_beta: filter bank CSP with the 8-32 Hz bands (data are band-passed 7-30 Hz); the wide-band
# (0.5-30 Hz) session runs also get fbcsp with all nine 4-40 Hz bands (PIPES_WB_EXTRA)
PIPES="${PIPES:-csp_lda_k2 ts_lr fbcsp_mu_beta eegnet shallow}"
PIPES22="${PIPES22:-csp_lda_k4 ts_lr fbcsp_mu_beta eegnet shallow}"
PIPES4="${PIPES4:-csp_lda ts_lr fbcsp_mu_beta eegnet shallow}"
PIPES_WB_EXTRA="${PIPES_WB_EXTRA-fbcsp}"
PIPES_NORM="${PIPES_NORM:-csp_lda_k2 ts_lr eegnet}"
NORM_DL="${NORM_DL-}"
PIPES_EXCL="${PIPES_EXCL:-csp_lda_k2 ts_lr}"
NORM_VARIANTS="${NORM_VARIANTS:-none ea zscore_calib ea_calib}"
PIPES_NULL="${PIPES_NULL:-csp_lda_k2 eegnet}"   # null control (permuted training labels)
REG=""
[ -n "$PATIENCE" ] && REG="$REG --patience $PATIENCE"
[ -n "$WEIGHT_DECAY" ] && REG="$REG --weight-decay $WEIGHT_DECAY"
[ -n "$DETERMINISTIC" ] && REG="$REG --deterministic"
# --mode session: checkpoint chosen on the end of the training sessions, not on random trials between
# fitted ones (SESSION_VAL=random gives the old behaviour)
REG="$REG --session-val ${SESSION_VAL:-tail}"
QUEUE=""
if [ -n "${JOBS:-}" ] && [ "$JOBS" -gt 1 ] && [ -z "$DRY_RUN" ]; then
  QUEUE="$ROOT/queue"
  mkdir -p "$QUEUE" && : > "$QUEUE/main.tsv" && : > "$QUEUE/post.tsv"
fi
DD=()    # arrays, so a data directory with spaces stays one argument
[ -n "$DATA_DIR" ] && DD=(--data-dir "$DATA_DIR")
DEV=()
[ -n "$DEVICE" ] && DEV=(--device "$DEVICE")
BNCI="bci_iv_2a bci_iv_2b"

run() {  # run <step-name> <command...>: logged, timed, never stops the whole matrix
  local name=$1; shift
  if [ -n "$DRY_RUN" ]; then echo "$*"; return; fi
  if [ -n "$QUEUE" ]; then   # JOBS > 1: training steps run in parallel later, the rest after them
    case "$2" in
      scripts/run_unified.py|scripts/run_eog_control.py) q=main ;;
      *) q=post ;;
    esac
    printf '%s\t%s\n' "$name" "$(printf '%q ' "$@")" >> "$QUEUE/$q.tsv"
    return
  fi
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
    --epochs "$EPOCHS" $REG --resume --out "$ROOT/$name" "${DD[@]}" "${DEV[@]}" $SUBJ "$@"
}

if [ -z "$DRY_RUN" ]; then
  mkdir -p "$ROOT/logs" "$ROOT/env"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  # confirmatory runs only from a frozen configuration: a paper-frozen-* tag on HEAD, no modified code
  FROZEN=$(git tag --points-at HEAD --list 'paper-frozen*' | head -n 1)
  if [ -z "$SMOKE" ] && [ -z "$ALLOW_UNFROZEN" ]; then
    if [ -z "$FROZEN" ] || [ -n "$(git status --porcelain --untracked-files=no -- src scripts configs)" ]; then
      echo "##### configuration not frozen: tag HEAD (git tag -a paper-frozen-v1) with clean src, scripts,"
      echo "##### configs, or set ALLOW_UNFROZEN=1 and mark the results exploratory"
      exit 1
    fi
  fi
  # without MNE_DATA, MOABB would download BNCI into its default location and set MNE_DATA in ~/.mne:
  # never start a long run that way (also not with SKIP_PREFLIGHT)
  [ -n "$MNE_DATA" ] || { echo "##### MNE_DATA is not set: point it to the BNCI files (make paper-fetch)"; exit 1; }
  if [ -z "$SKIP_PREFLIGHT" ]; then   # wrong package versions or missing data: stop now, not at 3 a.m.
    # shellcheck disable=SC2086
    python scripts/fetch_data.py --check "${DD[@]}" || { echo "##### PREFLIGHT FAILED (see above)"; exit 1; }
  fi
  { git rev-parse HEAD; echo "frozen tag: ${FROZEN:-none}"; git status --porcelain; } > "$ROOT/env/git.txt"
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
      # z-score / 0.5-4 s baseline of the normalization and window ablations (highpass = none at 7-30 Hz)
      # shellcheck disable=SC2086
      unified session_bipolar3_highpass bipolar3_highpass --mode session --datasets $BNCI --pipelines $PIPES
      # EOG ablation in the wide band (0.5-30 Hz), where ocular activity is still in the EEG; at 7-30 Hz
      # the highpass method equals none (configs/unified/bipolar3_highpass.yaml), so it is not run there
      for v in no_eog highpass regression_eog; do
        # shellcheck disable=SC2086
        unified "session_bipolar3_wb_$v" "bipolar3_wb_$v" --mode session --datasets $BNCI \
          --pipelines $PIPES $PIPES_WB_EXTRA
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
    exclusions)
      # does the exclusion list change the PhysioNet result? baseline = within_bipolar3_highpass_physionet
      for v in none extended; do
        # shellcheck disable=SC2086
        unified "within_physionet_excl_$v" "bipolar3_highpass_excl_$v" --mode within \
          --datasets physionet --pipelines $PIPES_EXCL --n-outer 5
      done
      for p in $PIPES_EXCL; do
        run "compare_exclusions_$p" python scripts/compare_unified.py \
          --runs "koellod=$ROOT/within_bipolar3_highpass_physionet" \
                 "none=$ROOT/within_physionet_excl_none" "extended=$ROOT/within_physionet_excl_extended" \
          --pipelines "$p" --reference "koellod:$p" --out "$ROOT/compare_exclusions_$p"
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
      run eog_control python scripts/run_eog_control.py --out "$ROOT/eog_control" $EOG_SUBJ
      # the band of the main EEG analysis, and cross-subject (does the gaze-to-class mapping generalize?)
      # shellcheck disable=SC2086
      run eog_control_7_30 python scripts/run_eog_control.py --band 7 30 --out "$ROOT/eog_control_7_30" $EOG_SUBJ
      # shellcheck disable=SC2086
      run eog_control_loso python scripts/run_eog_control.py --cross-subject --out "$ROOT/eog_control_loso" $EOG_SUBJ
      # shellcheck disable=SC2086
      run eog_control_loso_7_30 python scripts/run_eog_control.py --cross-subject --band 7 30 \
        --out "$ROOT/eog_control_loso_7_30" $EOG_SUBJ ;;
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
      for p in $PIPES_WB_EXTRA; do   # models that run only in the wide band
        run "compare_session_wb_$p" python scripts/compare_unified.py \
          --runs "wbnone=$ROOT/session_bipolar3_wb_no_eog" "wbhp=$ROOT/session_bipolar3_wb_highpass" \
                 "wbreg=$ROOT/session_bipolar3_wb_regression_eog" --pipelines "$p" \
          --reference "wbnone:$p" --out "$ROOT/compare_session_wb_$p"
      done
      # per model, regression vs highpass: all pairs of model x variant would test meaningless pairs
      for p in $PIPES; do
        run "compare_within_bnci_$p" python scripts/compare_unified.py \
          --runs "hp=$ROOT/within_bipolar3_highpass_bnci" "reg=$ROOT/within_bipolar3_regression_eog_bnci" \
          --pipelines "$p" --reference "hp:$p" --out "$ROOT/compare_within_bnci_$p"
      done
      # post hoc: transfer from PhysioNet and the session protocol against LOSO, same 2a/2b subjects
      # (LOSO and transfer test all trials of a subject, the session protocol only the later session)
      for p in $PIPES; do
        for t in 2a 2b; do
          run "compare_transfer_${t}_$p" python scripts/compare_unified.py \
            --runs "loso=$ROOT/within_bipolar3_highpass_bnci" "transfer=$ROOT/cross_physionet_to_bci_iv_$t" \
                   "session=$ROOT/session_bipolar3_no_eog" --pipelines "$p" \
            --reference "loso:$p" --out "$ROOT/compare_transfer_${t}_$p"
        done
      done ;;
    norm)
      # normalization / alignment ablation on the cross-subject protocols (+ session); the z-score
      # baselines are the bipolar3_highpass runs of the within / cross / pooled phases
      for v in $NORM_VARIANTS; do
        cfg="bipolar3_norm_$v"
        # shellcheck disable=SC2086
        unified "norm_${v}_within_physionet" "$cfg" --mode within --datasets physionet \
          --pipelines $PIPES_NORM --n-outer 5
        # shellcheck disable=SC2086
        unified "norm_${v}_within_bnci" "$cfg" --mode within --datasets $BNCI --pipelines $PIPES_NORM $NORM_DL \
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
        pipes="$PIPES_NORM"
        [ "$proto" = within_bnci ] && pipes="$PIPES_NORM $NORM_DL"
        for p in $pipes; do
          run "compare_norm_${proto}_$p" python scripts/compare_unified.py --runs "${runs[@]}" \
            --pipelines "$p" --reference "zscore:$p" --out "$ROOT/compare_norm_${proto}_$p"
        done
      done ;;
    window)
      # does the first 0.5 s after the cue carry class information that is not motor imagery?
      # PhysioNet shows the target on the left / right of the screen (lateral cue), 2a/2b in the centre
      # shellcheck disable=SC2086
      unified window0_within_physionet bipolar3_window0 --mode within --datasets physionet \
        --pipelines $PIPES --n-outer 5
      # shellcheck disable=SC2086
      unified window0_within_bnci bipolar3_window0 --mode within --datasets $BNCI --pipelines $PIPES \
        --n-outer 0 --min-val-subjects 2
      # shellcheck disable=SC2086
      unified window0_session bipolar3_window0 --mode session --datasets $BNCI --pipelines $PIPES ;;
    smr)
      # resting-state SMR predictor (R01) vs per-subject accuracy; descriptive, needs DATA_DIR with R01
      if [ -n "$DATA_DIR" ]; then
        run smr_analysis python scripts/smr_analysis.py --data-dir "$DATA_DIR" \
          --runs "within=$ROOT/within_bipolar3_highpass_physionet" "handsfeet=$ROOT/hands_feet_control" \
          --out "$ROOT/smr"
      else
        echo "##### smr skipped: DATA_DIR (PhysioNet EDF) is not set"
      fi ;;
    handsfeet)
      if [ -n "$DATA_DIR" ]; then
        # shellcheck disable=SC2086
        run hands_feet_control python scripts/run_hands_feet_control.py --data-dir "$DATA_DIR" \
          --out "$ROOT/hands_feet_control" $SUBJ
      else
        echo "##### handsfeet skipped: DATA_DIR (PhysioNet EDF) is not set"
      fi ;;
    residual)
      # EEG beyond EOG, trial by trial, against the EOG-only classifier of the same session split
      for v in no_eog regression_eog wb_no_eog wb_regression_eog; do
        run "eog_residual_$v" python scripts/eog_residual_test.py \
          --eeg-run "$ROOT/session_bipolar3_$v" --eog-run "$ROOT/eog_control" \
          --out "$ROOT/eog_residual_$v"
      done ;;
    null)
      # null control: the same evaluation with permuted training labels must give chance accuracy;
      # above chance = test information leaks into training, selection or preprocessing (descriptive)
      # shellcheck disable=SC2086
      unified null_session bipolar3_regression_eog --mode session --datasets $BNCI --pipelines $PIPES_NULL \
        --shuffle-train-labels
      # shellcheck disable=SC2086
      unified null_within_physionet bipolar3_highpass --mode within --datasets physionet \
        --pipelines $PIPES_NULL --n-outer 5 --shuffle-train-labels
      # shellcheck disable=SC2086
      unified null_within_bnci bipolar3_highpass --mode within --datasets $BNCI --pipelines $PIPES_NULL \
        --n-outer 0 --min-val-subjects 2 --shuffle-train-labels
      # shellcheck disable=SC2086
      unified null_pooled_stratified bipolar3_highpass --mode pooled --stratify --datasets physionet $BNCI \
        --pipelines $PIPES_NULL --min-val-subjects 5 --shuffle-train-labels
      run null_control_report python scripts/null_control_report.py --root "$ROOT" --out "$ROOT/null_control" ;;
    confirm)
      run confirmatory python scripts/confirmatory_tests.py --root "$ROOT" --out "$ROOT/confirmatory" ;;
    equivalence)
      # post hoc: TOST, minimal detectable effects, pooled effect per decision (after all compares)
      run equivalence python scripts/equivalence_tests.py --root "$ROOT" --out "$ROOT/equivalence" ;;
    collect)
      # everything under ROOT in one SQLite file plus ROOT/INDEX.md (the CSVs stay the source)
      run collect_results python scripts/collect_results.py --root "$ROOT" ;;
    window_compare)
      for proto in within_physionet within_bnci session; do
        case $proto in
          within_physionet) base=within_bipolar3_highpass_physionet ;;
          within_bnci) base=within_bipolar3_highpass_bnci ;;
          session) base=session_bipolar3_highpass ;;
        esac
        for p in $PIPES; do
          run "compare_window_${proto}_$p" python scripts/compare_unified.py \
            --runs "w05=$ROOT/$base" "w0=$ROOT/window0_$proto" --pipelines "$p" \
            --reference "w05:$p" --out "$ROOT/compare_window_${proto}_$p"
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
if [ -n "$QUEUE" ]; then
  # longest steps first by the timings of an earlier run (default: the smoke run), failed training
  # steps retried alone (RETRIES), hung steps killed after STEP_TIMEOUT minutes (empty = no limit)
  TIMINGS="${TIMINGS-results/paper_smoke/status.tsv}"
  QOPTS=(--prep-jobs "${PREP_JOBS:-4}" --retries "${RETRIES:-1}")
  [ -n "$TIMINGS" ] && [ -f "$TIMINGS" ] && [ "$TIMINGS" != "$ROOT/status.tsv" ] && QOPTS+=(--timings "$TIMINGS")
  [ -n "$STEP_TIMEOUT" ] && QOPTS+=(--timeout "$STEP_TIMEOUT")
  [ -n "$THREADS" ] && QOPTS+=(--threads "$THREADS")
  python scripts/run_queue.py --jobs "$JOBS" --root "$ROOT" --main "$QUEUE/main.tsv" --post "$QUEUE/post.tsv" \
    "${QOPTS[@]}"
fi
echo "##### ALL DONE $(date '+%F %T')"
if [ -z "$DRY_RUN" ] && [ -f "$ROOT/status.tsv" ]; then
  python - "$ROOT/status.tsv" "${SMOKE:+smoke}" <<'PY'
import sys
import pandas as pd
s = pd.read_csv(sys.argv[1], sep="\t", names=["step", "start", "end", "rc"])
s["minutes"] = (pd.to_datetime(s.end) - pd.to_datetime(s.start)).dt.total_seconds() / 60
print(s[["step", "minutes", "rc"]].round(1).to_string(index=False))
s["base"] = s.step.str.split("@").str[0]   # "<step>@retryN" is a later attempt of <step>
last = s.groupby("base", sort=False).tail(1)   # resumed runs append: the last attempt counts
print(f"total {s.minutes.sum():.0f} min (sum over steps), failed steps: {list(last.base[last.rc != 0]) or 'none'}")
if len(sys.argv) > 2 and sys.argv[2] == "smoke":
    print("smoke = 7 subjects, 1 seed, 1 epoch; the full run has all subjects (PhysioNet ~106),"
          " 5 seeds and 50 epochs: deep models scale roughly with subjects x seeds x epochs")
PY
fi
