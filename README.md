# Motor imagery (left vs right hand) on EEGMMIDB: cross-subject evaluation without leakage

Author: Grzegorz Szczepanek. Developed within **KN Neuron**, Neuroinformatics Student Research Group, Wrocław University of Technology. Contributors: see the git history.

Left/right-hand motor imagery classification on the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (109 subjects, 64 channels, 160 Hz). The project started from a pipeline reporting 84% and turned into a study of what that number actually measured, under a strict subject-level protocol. It then grew into a paper study of ocular leakage in motor imagery decoding across five public datasets (next section).

## Paper study: ocular leakage across five datasets (December 2026)

Question: how much of left/right motor imagery decoding comes from the eyes (gaze towards the target, saccades, blinks) rather than from the motor cortex, and does it depend on where the cue appears on the screen?

| dataset | subjects | channels | cue | eye channels |
|---|---|---|---|---|
| PhysioNet EEGMMIDB | 105 | 64 | target on the left or right of the screen | none (F7 - F8 as a proxy) |
| BCI Competition IV 2a | 9 | 22 + 3 EOG | central arrow | 3 EOG |
| BCI Competition IV 2b | 9 | 3 bipolar + 3 EOG | central arrow | 3 EOG |
| Dreyer et al. 2023 | 80 (7 of 87 flagged as faulty by the authors) | 27 + 3 EOG | central arrow, then a feedback bar on the side | 3 EOG (bipolar VEOG, HEOG) |
| Stieger et al. 2021 | 62 (session 1) | 62 | target at the edge of the screen 2 s before the cursor | none |

Four confirmatory hypotheses with six tests (Holm over the family) were fixed in [`docs/paper/HYPOTHESES.md`](docs/paper/HYPOTHESES.md) and the configuration was frozen (tag `paper-frozen-v2`) before the main run. Everything added later is marked there as post hoc, with its plan written before the analysis where possible (Dreyer2023, Stieger2021, class alternation, fold-split sensitivity). Main results (accuracy on unseen subjects or sessions, chance 50%):

| finding | evidence |
|---|---|
| **The horizontal eye proxy decodes left/right far better than up/down** (H4, confirmed). | PhysioNet, same 105 subjects: F7 - F8 below 4 Hz is 27.6 pp [24.6, 30.6] more accurate for left/right (target on the side) than for both fists/feet (target at the top or bottom), p_holm = 8·10^-18. Replicated on Stieger2021 (62 subjects, another lab): 60.1% vs 49.1%, +11.0 pp [9.2, 12.8], p_holm < 10^-10, while a motor-channel model is at chance in the same window. |
| **EOG carries the class even with a central cue.** | 2a, EOG channels only, cross-subject: 66.0% [58.4, 73.6], 9/9 subjects above chance with a causal filter, from ~0.25 s after the arrow (the confirmatory zero-phase test gave 59.1%, p = 0.051: the zero-phase filter smears the saccade over neighbouring trials). Dreyer2023: 62.1% [59.8, 64.6] in the first 1.25 s (bipolar EOG, causal filter). 2b: 54.9%, not significant. |
| **Motor-cortex decoders at 7-30 Hz barely use it.** | Removing the eyes changes EEG accuracy by less than 1.4 pp: EOG regression in 2a/2b (H2, null) and ICA in 2a and Dreyer2023 (all five models equivalent within ±2 pp in Dreyer2023, TOST with Holm). Mu and beta bands carry the information and do not change with eye removal; only delta (1-4 Hz) loses accuracy (Dreyer2023 -2.4 pp). |
| **Wide-band decoders do use it.** | The "84%" setting (64 channels, 0.5-45 Hz, from the cue): a linear model on mean amplitudes reaches 76% and its activation patterns (Haufe et al. 2014) peak at T9, FT7, F7, T7, the lateral frontal edge where horizontal eye movements project. In Dreyer2023 the same model drops from 69.8% to 59.6% when ICA removes the eye components (-10.2 pp [8.1, 12.4], p = 5·10^-13, 80 subjects). |
| **EOG regression can fail silently.** | In Dreyer2023, 159 of 160 records have regression coefficients above 1 (2a: max 0.51, 2b: 0.12); regression removes broadband artefacts shared by EEG and EOG together with the signal and lowers accuracy by 3-8 pp. With ICA the drop disappears. Check the coefficients before trusting a regression result (`scripts/eog_regression_qc.py`). |
| **Removing 0-0.5 s after the cue does not remove the eyes** (H3, null). | The drop is the same in PhysioNet and 2a/2b (+0.35 pp, p = 0.28; with a causal filter +0.9 pp, p = 0.10): on three bipolar channels at 7-30 Hz the first half second adds almost nothing anyway. |
| **Results do not depend on the random fold assignment.** | PhysioNet with 10 different subject-to-fold draws: group means move by 0.65-1.42 pp, less than half of the CI over subjects; H4 is significant and H3 null under every draw. |
| **PhysioNet trial order is not random.** | The class alternates in 75.5% of consecutive trials (2a 57%, Dreyer2023 57%), and EEG before the cue decodes the previous trial (54.4%, p_holm < 0.001). This does not inflate the motor imagery results (alternation vs repeat trials differ by less than 1 pp in all five models); the "84%" models are instead hurt by it: EEGNet in that setting (83.0%, the original number reproduced) scores 88.6% on repeat vs 81.1% on alternation trials (p = 8·10^-7), the linear amplitude model 83.6% vs 73.7%, because the gaze left on the previous target's side carries into the next trial. |

Start with [`notebooks/final_report.ipynb`](notebooks/final_report.ipynb): the whole study as one story with the key figures (in Polish). Where everything is: results per analysis in `results/<analysis>/` (not in git, archived separately), the detailed notebook [`notebooks/motor_imagery.ipynb`](notebooks/motor_imagery.ipynb) (part 3: every analysis with figures, in Polish), methods in [`docs/paper/METHODS.md`](docs/paper/METHODS.md), plans and results in [`docs/paper/HYPOTHESES.md`](docs/paper/HYPOTHESES.md), open items in [`docs/paper/TODO.md`](docs/paper/TODO.md). Reproduce: `make paper` (main matrix, tag `paper-frozen-v2`), then `make post-hoc` (every later analysis and the notebook, tag `paper-frozen-v3`); see "Reproduce" below.

## Origin: the 84% on PhysioNet

### Results at a glance

Accuracy on unseen subjects, left vs right hand, chance 50%. Brackets: 95% bootstrap CI over subjects.

| # | Experiment | Data | Split | Result |
|---|---|---|---|---|
| 1 | Original 4-way pipeline (`train.py`) | MI, binary left/right | by subject 60/20/10/10, holdout ~10 subjects, 5 seeds | **84.3 ± 2.8** (holdout) |
| 2 | Same old setting, rerun | MI, 64 ch, 0.5-45 Hz, 0-4 s | N-LNSO, 106 subjects | **83.5 [81.5, 85.5]** |
| 3 | Eye signal only (F7 and F8, below 4 Hz) | MI, 2 frontal channels | N-LNSO, 106 subjects | 81.3 [79.1, 83.4] |
| 4 | Motor imagery after eye regression | MI, 21 motor ch, 7-30 Hz, 0.5-4 s | N-LNSO, 106 subjects | **66.6 [64.2, 69.1]** |
| 5 | Executed movement, same settings, Tangent Space + LR | MM, 21 motor ch, 7-30 Hz, 0.5-4 s | N-LNSO, 106 subjects | 69.8 [67.0, 72.4] |
| 6 | Replicated published setup, left vs right | MI, 103 subjects | random instances / by subject | 69.8 / **51.2** [50.4, 52.1] |

Rows 2 to 6 are the same protocol and the same subjects, so they are comparable. Row 1 used a single small holdout.

### Main findings

All numbers are accuracy on unseen subjects (N = 106), mean over subjects with a 95% bootstrap CI over subjects. Chance is 50%.

| Question | Result |
|---|---|
| Does the original ~84% reproduce? | Yes, 83.5% (64 channels, 0.5 to 45 Hz). |
| Where does it come from? | Most likely eye and gaze signal rather than motor imagery. Frontal channels F7/F8 below 4 Hz alone give 81.3% (EEGNet). An LDA on F7 and F8 alone gives 77.4%. The cue appears on the left or right of the screen. The evidence is circumstantial: the dataset has no EOG channel, and F7/F8 also record frontal EEG and slow cortical potentials. |
| Honest motor imagery accuracy? | **66.6% [64.2, 69.1]** (EEGNet, 21 motor channels, frontal channels regressed out per subject, 7 to 30 Hz, 0.5 to 4 s). 68.8% if the first 0.5 s after the cue is included. |
| Does executed movement do better? | Only with covariance methods: 69.8% [67.0, 72.4] (Tangent Space + LR) vs 64.5% for imagery. EEGNet does not improve (64.7%). |
| Does hyperparameter tuning help? | No. Nested tuning gives 66.4% vs 66.6% for EEGNet (40 of 288 grid combinations) and changes the other models by -0.2 to +1.2 pp. |
| Does a spatial EEGNet-Transformer help? | No, it is the weakest model: 63.9% [61.5, 66.3]. |
| Do very high published numbers hold up? | We replicated a CNN-GRU 5-class setup ([Bouchane et al. 2025, Sensors 25(5):1399](https://www.mdpi.com/1424-8220/25/5/1399)) from its description. With a random instance split we obtain 80.2% balanced accuracy. When the six channel pairs of the same window stay on one side of the split it drops to 20.9% (chance is 20%), and with a subject-level split to 20.7%. Left/right on 103 subjects: 69.8% with a random split, 51.2% [50.4, 52.1] by subject. |

Every number with its data, channels, band, window, split and model: [`docs/results.md`](docs/results.md).

Caveats: the MI configuration was chosen after looking at results on the same folds, so the 66.6% is exploratory; the replication follows the paper's description, not its code, and the paper does not state its main split.
Full history, every table and every mistake made along the way: [`docs/lab_notebook.md`](docs/lab_notebook.md) (Polish).

## Evaluation protocol (N-LNSO)

* Splits are by subject, before any processing. 5 outer folds of ~21 test subjects; each subject is a test subject exactly once, scored by a model that never saw it.
* Inside the training subjects, ~15% are held out to select the best epoch; the test fold is used once.
* Normalization is per subject and label-free (z-score, EMS or Euclidean alignment). Eye-channel regression is per subject and runs before normalization.
* 3 seeds per model; the subject is the independent unit for all CIs (bootstrap over subjects, Wilcoxon with Holm correction for paired comparisons).
* Hyperparameter tuning, when used, is nested in the training subjects.

```
Split subject IDs into 5 groups (~21 subjects each), before any processing. Repeat for fold 1..5:

  fold 1:  [ TEST ][  ...  ][  ...  ][  ...  ][  ...  ]
  fold 2:  [  ...  ][ TEST ][  ...  ][  ...  ][  ...  ]
  ...                                         (every subject is in TEST exactly once)

  one fold:  4 groups (~85 subjects) -> TRAIN (~72) + VAL (~13, random subjects, 15%)
             per-subject preprocessing, no labels (EOG regression, then z-score / EA / EMS)
                 |                    |                      |
          fit the network      pick the best epoch     TEST: one evaluation by a model
          (3 seeds)            on VAL                  that never saw these subjects

  tuned variant: inside the 85 training subjects, 3 subject groups; each candidate is trained on 2
                 groups and scored on the 3rd; the best is refit on all 85, then TEST once.

  result: accuracy per subject (mean of 3 seeds) -> mean over 106 subjects + bootstrap 95% CI over subjects
```

## Reproduce

```bash
poetry install                       # or: pip install -r requirements.txt
make test                            # 299 tests, ~5 min, no data needed
make all                             # everything from scratch (GPU, several hours): results/final/
```

`scripts/run_all.sh` runs every experiment (phases: `mi mm legacy main replication tuned`), saves training curves, logs, environment and figures, and writes `results/final/REPORT.md`. Select phases with `PHASES="replication"`, point to local EDF files with `DATA_DIR=/path`. Finished models are reused, so an interrupted run can simply be restarted. Without `DATA_DIR`, data is downloaded with kagglehub.

### Paper experiments: PhysioNet + BCI Competition IV 2a / 2b

All three datasets go through one loader (`src/datasets`, details in [`docs/datasets.md`](docs/datasets.md)) and `scripts/run_unified.py`. BNCI files (2a, 2b) are read from `MNE_DATA` (licence CC BY-ND 4.0: never commit them), PhysioNet EDF files from `DATA_DIR`. On a new machine, in this order (both directories outside the repository):

```bash
make paper-env                                                   # exact versions (requirements-paper.txt)
make paper-fetch MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb      # BNCI 2a/2b + PhysioNet runs 4/6/8/10/12/14, then check
make paper-smoke MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb      # tests + whole matrix on 7 subjects, 1 seed, 1 epoch; prints timings
make paper MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb            # full matrix, seeds 0-4 (run in tmux or with nohup)
```

Before the full run, freeze the configuration: commit, then `git tag -a paper-frozen-v1 -m "configuration fixed before confirmatory runs"` and push the tag. `make paper` refuses to start without a `paper-frozen-*` tag on HEAD or with modified code in `src`, `scripts`, `configs` (`ALLOW_UNFROZEN=1` overrides; such results are exploratory), and the tag is saved in `run_meta.json` and `env/git.txt`. Window, band and channels were chosen on PhysioNet folds and classical models on 2a/2b were previewed (`results/preview`), so PhysioNet and the classical 2a/2b numbers are exploratory; confirmatory are only results of the frozen configuration not seen before the tag. The four confirmatory hypotheses and their six tests (Holm over the family) are fixed in [`docs/paper/HYPOTHESES.md`](docs/paper/HYPOTHESES.md) and computed by `scripts/confirmatory_tests.py` (phase `confirm`); every other comparison is descriptive.

On one GPU, `JOBS=6 make paper ...` trains six runs at a time (small models leave the card mostly idle; data are cached first, comparisons run afterwards, see `scripts/run_queue.py`), and `PROFILE=lean` keeps seeds 0-2, drops Shallow and runs the normalization ablation with classical models plus EEGNet in LOSO 2a/2b only. Deep models use early stopping (`PATIENCE=10`, best epoch restored) and L2 weight decay (`WEIGHT_DECAY=1e-4`); with `--resume` every finished (fold, seed) is saved, so a crash loses at most one training. `make paper-check` only checks versions and files (no network); the night script runs the same check before starting and stops if anything is missing (`SKIP_PREFLIGHT=1` to override). `make paper-dry` prints every command. A subset: `PHASES="session eog compare" SEEDS=0 DEVICE=mps bash scripts/run_paper_night.sh`. On GPU, install the CUDA build of the pinned torch version before `make paper-env`.

After the main matrix, `make post-hoc MNE_DATA=... DATA_DIR=...` (`scripts/run_post_hoc.sh`) runs every later analysis in order: Dreyer2023, H1/H3 with the causal filter, ICA, the regression check, spatial patterns, EEG in time and bands, Stieger2021 (downloads session 1, ~38 GB), class alternation, fold-split sensitivity, and executes the notebook. Finished steps are skipped; the commit and `pip freeze` go to `results/post_hoc/`.

Everything lands in `results/paper/` (one directory per run, `logs/`, `status.tsv`, `env/`). Every run uses `--resume`, so after a crash the same command continues from the last finished (pipeline, dataset). Each run directory holds `per_subject.csv` (with `subject_uid`), `per_trial.csv`, `summary.csv`, `run.log` and `run_meta.json` (git commit, package versions, preprocessing code hash, all settings).

| paper table | protocol | command (one row of the night script) |
|---|---|---|
| EOG handling ablation at 7-30 Hz, within subject | train session T -> E (2a), 1-3 -> 4-5 (2b) | `run_unified.py --mode session --config configs/unified/bipolar3_{no_eog,regression_eog}.yaml --datasets bci_iv_2a bci_iv_2b` |
| EOG handling ablation, wide band 0.5-30 Hz | same | `run_unified.py --mode session --config configs/unified/bipolar3_wb_{no_eog,highpass,regression_eog}.yaml --datasets bci_iv_2a bci_iv_2b` |
| 22 channels, 2a | same | `run_unified.py --mode session --config configs/unified/common22_regression.yaml --datasets bci_iv_2a --pipelines csp_lda_k4 ts_lr fbcsp_mu_beta eegnet shallow` |
| full classification, 2a (4 classes) and PhysioNet (4 classes) | session (2a), N-LNSO / LOSO | `run_unified.py --config configs/unified/common22_4class.yaml --mode {session,within} --pipelines csp_lda ts_lr fbcsp_mu_beta eegnet shallow` |
| transfer on the shared classes (left, right, feet) | train PhysioNet, test 2a | `run_unified.py --config configs/unified/common22_3class.yaml --mode cross --train-dataset physionet --test-dataset bci_iv_2a --datasets physionet bci_iv_2a` |
| window ablation: 0-4 s vs 0.5-4 s after the cue (lateral cue in PhysioNet, central in 2a/2b) | within, LOSO, session | `run_unified.py --config configs/unified/bipolar3_window0.yaml` against `bipolar3_highpass.yaml` |
| normalization / alignment ablation | within, cross, pooled, session | `run_unified.py --config configs/unified/bipolar3_norm_{none,ea,zscore_calib,ea_calib}.yaml` against the z-score baseline `bipolar3_highpass.yaml` |
| ocular leakage control | EOG channels only, same split | `run_unified.py ... --eog-control` (inside any session run) or `run_eog_control.py --out results/paper/eog_control` |
| cross-subject inside a dataset | N-LNSO (PhysioNet 5 folds), LOSO for 2a / 2b | `run_unified.py --mode within --n-outer 0 --min-val-subjects 2 --datasets bci_iv_2a bci_iv_2b` |
| cross-dataset transfer | train PhysioNet, test all 2a / 2b subjects | `run_unified.py --mode cross --train-dataset physionet --test-dataset bci_iv_2a --datasets physionet bci_iv_2a` |
| pooled datasets | N-LNSO, folds stratified by dataset, optional 45 training trials per subject | `run_unified.py --mode pooled --stratify [--train-trials-per-subject 45]` |
| statistics | paired by `subject_uid` | `compare_unified.py --runs reg=... none=... hp=... --reference reg:csp_lda_k2 --out ...` |

Why two bands: at 7-30 Hz the band-pass already removes what the `highpass` EOG method (1 Hz) would cut, so `highpass` equals `none` there (X differs by <0.1% on real 2a/2b data) and `bipolar3_highpass` is in effect "no EOG removal"; it stays the common baseline of the cross-subject runs, described as such. The EOG methods only differ in the wide band, where slow ocular activity is still in the EEG. Comparisons run per model, against `none` in the same band.

Normalization: by default every (subject, session) is z-scored per channel with statistics from all its trials, without labels but transductively (the whole test session is used). The ablation compares no normalization, z-score, Euclidean Alignment ([He & Wu 2020](https://doi.org/10.1109/TBME.2019.2913914): each trial times R^-1/2, R the session's mean covariance) and both with statistics from the first 20 trials of the session only (`norm_fit: first_n`, a label-free calibration that an online system can do).

Binary vs full classification: the class set is a config key (`classes`, default left and right hand, so every older config stays binary). PhysioNet cue codes T1/T2 mean left/right fist in runs 4, 8, 12 and both fists/both feet in runs 6, 10, 14; the adapter names them by run. Accuracy, its chance level (1/K), the per-subject binomial threshold, Cohen's kappa (the competition metric for 2a) and the Wolpaw ITR are reported per run; `compare_unified.py` runs paired tests only between runs with the same number of classes and compares binary with full classification through ITR and kappa.

Only `--mode session` numbers may be compared with the competition or with within-session benchmarks; the other modes test unseen subjects. `compare_unified.py` writes `report.md`, CSVs and a per-subject figure: per-subject exact binomial test against chance, group Wilcoxon against chance, Friedman over conditions, paired Wilcoxon with Holm correction and the rank-biserial effect size, bootstrap CIs over subjects. Seeds are averaged per subject before any test; the subject is the independent unit.

## The 4-way pipeline (`train.py`)

The first version of the project, designed before the study above, and methodologically sound: subjects are split **before any preprocessing** into TRAIN 60% / VAL 20% / DEV 10% / HOLDOUT 10%. VAL selects the checkpoint (early stopping), DEV compares models and preprocessing, grid searches use GroupKFold on TRAIN+VAL subjects only, and the HOLDOUT is evaluated once at the end. There is no leakage between subjects. Its holdout result (84.3%, mean of 5 seeds) is the number that started the study, and it reproduced (83.5%) under the N-LNSO protocol. It was the right design for the question as it was then posed; what the study found is a property of the data (most likely eye and gaze signal), not a flaw of the pipeline.

N-LNSO keeps the same principles and changes one thing: instead of a single holdout of ~10 subjects (noisy), five rotating test folds of ~21 subjects, so every subject is tested once and the CIs are over all 106. A 4-way run with a larger holdout (e.g. 20 subjects) is a reasonable alternative when a single final number is wanted.

```
4-way subject split:
  - TRAIN   (60%)  gradient descent, backprop
  - VAL     (20%)  early stopping, checkpoint selection
  - DEV     (10%)  model / preprocessing comparison across stages
  - HOLDOUT (10%)  touched ONCE at the very end, reported result

  ┌─────────────────────────────────────────────────────────┐
  │  Split subject IDs (before ANY preprocessing)           │
  │  ┌───────┐ ┌─────┐ ┌─────┐ ┌─────────┐                  │
  │  │ TRAIN │ │ VAL │ │ DEV │ │ HOLDOUT │                  │
  │  └───┬───┘ └──┬──┘ └──┬──┘ └────┬────┘                  │
  │      │        │       │         │                       │
  │  Preprocess  Preprocess  Preprocess  Preprocess         │
  │  (separate)  (separate)  (separate)  (separate)         │
  │      │        │       │         │                       │
  │      ▼        ▼       │         │ (locked away)         │
  │   train()  checkpoint │         │                       │
  │      │     selection  │         │                       │
  │      │        │       │         │                       │
  │  Stages 1-6   │       ▼         │                       │
  │  grid search  │   evaluate      │                       │
  │  CV on train+ │   best model    │                       │
  │  val subjects │   on DEV        │                       │
  │      │        │       │         │                       │
  │  Stage 7:     │       │         ▼                       │
  │  final retrain│       │    ONE evaluation               │
  │  with best    │       │    (reported result)            │
  │  config       │       │                                 │
  └─────────────────────────────────────────────────────────┘

  Stages 2-6 (CV, grid searches): GroupKFold on TRAIN+VAL only
  Stage 1 (single run):           train on TRAIN, checkpoint on VAL, eval on DEV
  Stage 7 (final retrain):        train on TRAIN, checkpoint on VAL, eval on DEV
  Stage 8 (holdout):              ONE evaluation on HOLDOUT, the reported result
```

Stages: single EEGNet run, EEGNet and ShallowConvNet grids, CSP + classical ML grid (LDA, SVM, RF, KNN, GB, LR, MLP), preprocessing grid (band, window, baseline), joint preprocessing x model grid, final retrain with the best configuration, one holdout evaluation. Grid searches write a CSV checkpoint and resume after a crash or `Ctrl+C`; the final retrain saves full learning curves.

```bash
python train.py                                                  # default config (configs/default.yaml)
python train.py --config configs/full_binary_all_channels.yaml   # custom config
python train_multiple_splits.py --config configs/full_binary_all_channels.yaml --runs 5   # repeated splits
```

Example of the final output (5 seeds, run of 2026-03-20). The best configuration differs between seeds, the Dev score is higher than the holdout score:

```
 Seed  |  Dev Acc   | Holdout Acc  | Best Model
  42   |   0.9167   |    0.8326    | EEGNet(f1=8,d=2,do=0.25,lr=0.001)
  43   |   0.8170   |    0.8968    | EEGNet(f1=8,d=2,do=0.5,lr=0.0005)
  44   |   0.8727   |    0.8197    | EEGNet(f1=8,d=2,do=0.25,lr=0.001)
  45   |   0.8250   |    0.8374    | EEGNet(f1=16,d=2,do=0.5,lr=0.001)
  46   |   0.9286   |    0.8286    | EEGNet(f1=8,d=2,do=0.5,lr=0.001)
MEAN Dev Acc:     0.8720 ± 0.0457
MEAN Holdout Acc: 0.8430 ± 0.0275
```

Any field can be overridden with a partial YAML (`data.n_subjects`, `training.epochs`, ...). Usage from a notebook, the data flow, module mapping and a guide to adding a model, a preprocessing step or a stage: [`docs/legacy_pipeline.md`](docs/legacy_pipeline.md).

Known issues of this pipeline (details in [`docs/code_review_map.md`](docs/code_review_map.md)): the grid-search loops had an indentation bug introduced during the March refactoring, fixed and covered by tests; the CV score in the grids is the best accuracy over epochs on the evaluated fold, so Dev accuracy is optimistic (the holdout is not affected); it was not re-run end to end after the refactoring.

## Repository layout

```
src/eval/         N-LNSO, models behind one interface, tuning, statistics, simulations
src/data/         loading, preprocessing, per-subject normalization
src/models/       EEGNet, ShallowConvNet, EEGNet-Transformer
src/replication/  replication of the CNN-GRU 5-class setup
src/ba/           BrainAccess module (not validated on real data yet)
src/datasets/     one loader for PhysioNet, BCI IV 2a / 2b and Dreyer2023 (docs/datasets.md); Stieger2021 cue epochs
scripts/          run_all.sh, run_paper_night.sh, run_post_hoc.sh, analyses, figures, reports
configs/          one YAML per experiment
tests/            299 tests, incl. end-to-end on synthetic EDF files
docs/             lab notebook, research plan, protocol, related work; docs/paper/: hypotheses, methods, TODO
train.py ...      the 4-way pipeline (see above and docs/legacy_pipeline.md)
notebooks/        final_report.ipynb: the study in one story; motor_imagery.ipynb: data, pipeline, every analysis; archive/ = old exploration
```

## Documentation

| file | content |
|---|---|
| [`docs/results.md`](docs/results.md) | all results in tables: data, split, settings, accuracy with CI |
| [`docs/lab_notebook.md`](docs/lab_notebook.md) | chronological log: all runs, results, conclusions, mistakes (Polish) |
| [`docs/code_review_map.md`](docs/code_review_map.md) | what each module does, suggested review order, known problems |
| [`docs/legacy_pipeline.md`](docs/legacy_pipeline.md) | the earlier 4-way pipeline (`train.py`) and how to extend it |
| [`docs/protocol_eksperymentu.md`](docs/protocol_eksperymentu.md), [`docs/research_plan.md`](docs/research_plan.md), [`docs/related_work.md`](docs/related_work.md) | protocol, plan, literature (some citations marked "to verify") |
| [`docs/TODO.md`](docs/TODO.md) | team task list |

## Limitations

* EEGMMIDB and Stieger2021 have no EOG channel, so there the eye explanation rests on the frontal proxy and on controls (target position, time course, activation patterns); frontal EEG and slow cortical potentials cannot be fully excluded. The direct evidence comes from the datasets with EOG (2a, 2b, Dreyer2023). A dedicated protocol (central cue, fixation, recorded EOG) is the planned next step.
* 2a and 2b have 9 subjects each: the smallest one-sided Wilcoxon p is 0.002, so their null results are weak evidence of absence (minimum detectable effects in `docs/paper/HYPOTHESES.md`).
* The post hoc analyses were run after seeing the confirmatory results; they are labelled as such and their p-values are not part of the confirmatory family.
* Data licences: BNCI 2a/2b CC BY-ND 4.0, Dreyer2023 CC BY 4.0, Stieger2021 CC BY-NC 4.0 (non-commercial); raw data are never committed.
* Own BrainAccess recordings are too short (one subject, minutes) for any conclusion; the BrainAccess code is prepared for larger data and untested on real recordings.
* `train.py` was not re-run end to end after the refactoring; the numbers in this README come from `src/eval/` (N-LNSO), apart from its original 84.3% holdout result.

## License

MIT, see [`LICENSE`](LICENSE). Copyright (c) 2026 KN Neuron, Grzegorz Szczepanek.
