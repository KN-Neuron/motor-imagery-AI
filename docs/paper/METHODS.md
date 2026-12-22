# Methods (draft, 2026-12-02, configuration frozen as git tag `paper-frozen-v1`)

Draft for the paper. Every statement about processing is checked against the code at the tag; the
file and function are given in brackets so the text can be re-checked after any change. Items marked
**[after runs]** need the server results. Citations: DOIs verified in Crossref.

## 1. Data

**PhysioNet EEG Motor Movement/Imagery Dataset** (EEGMMIDB; Schalk et al. 2004,
doi:10.1109/TBME.2004.827072; PhysioNet record doi:10.13026/C28G6P). 109 subjects, 64 EEG channels,
160 Hz, no EOG channels. We use the motor-imagery runs 4, 8 and 12 (imagined opening and closing of the
left or right fist; the target appears on the left or right side of the screen), about 45 trials per
subject. Cue = onset of the T1/T2 annotation (`src/datasets/physionet.py`). Following Köllőd et al.
(2023, doi:10.3390/electronics12122743, Sect. 2.1.1) we exclude subject 89 (incorrect labels) and
subjects 88, 92 and 100 (different trial timing; recorded at 128 Hz), leaving 105 subjects
(`src/data/subjects.py`, preset `koellod2023`). The dataset authors do not recommend exclusions; the
sensitivity to this choice is reported (Section 6). Runs 6, 10 and 14 (imagined both fists vs both feet,
target at the top or bottom of the screen) are used only in the hands/feet control (Section 5.4).

**BCI Competition IV dataset 2a** (Tangermann et al. 2012, doi:10.3389/fnins.2012.00055). 9 subjects,
22 EEG and 3 EOG channels, 250 Hz, two sessions on different days (T and E), four classes of motor
imagery cued by an arrow at the centre of the screen. We use left vs right hand (144 trials per session)
and, for the four-class analysis, all four classes. Each session starts with an EOG calibration block
(eyes open, closed, eye movements).

**BCI Competition IV dataset 2b** (Tangermann et al. 2012; recorded in the study of Leeb et al. 2007,
doi:10.1109/TNSRE.2007.906956). 9 subjects, 3 bipolar EEG channels around C3, Cz and C4, 3 EOG
channels, 250 Hz, five sessions (two screening sessions without feedback, three with feedback), left vs
right hand, 720 trials per subject. Cue at the centre of the screen.

Both BNCI datasets come from the same laboratory; their descriptions do not state whether subjects
overlap between 2a and 2b. This matters only for the pooled protocol (Section 3), where the same person
could appear in training and test under two identifiers.

## 2. Preprocessing

All datasets go through one loader with the same steps in the same order (`src/datasets/pipeline.py`,
`load_dataset`), configured per experiment by a YAML file in `configs/unified/`; nothing branches on the
dataset name except the adapter that reads the files. Per subject and session:

1. **Reference.** The native reference of each dataset (`reference: native`).
2. **Ocular artefacts** (`src/datasets/eog.py`), one of:
   - `none`: EOG channels are dropped, the EEG is unchanged;
   - `highpass`: 1 Hz high-pass on the EEG, EOG channels dropped (at the 7-30 Hz analysis band this is
     practically identical to `none`: the relative change of the data is below 0.1% for subject 1 of 2a and of 2b; it is a real ablation only in the 0.5-30 Hz band);
   - `regression_eog`: linear regression of the EOG channels out of every EEG channel (Gratton et al.
     1983, doi:10.1016/0013-4694(83)90135-9; MNE `EOGRegression`). Coefficients are fitted on the EOG
     calibration block of the session in 2a and on the whole session in 2b, which has no separate block
     in our loader; no labels are used. The regression is fitted on the signal before band-pass
     filtering. Quality check (`scripts/eog_regression_qc.py`): the largest absolute coefficient of
     each fit is reported; above 1 an EEG channel would carry more of the eye signal than the
     electrode at the eye, so the fit follows other shared signals and is not read as ocular
     correction. Largest coefficient per record: 2a at most 0.51, 2b at most 0.12 (all records
     plausible); Dreyer2023 median 3.9, 159 of 160 records implausible (Section 5.6).
3. **Montage** (`src/datasets/montage.py`). `bipolar3`: three bipolar derivations FC3-CP3, FCz-CPz and
   FC4-CP4 in PhysioNet and 2a, approximating the native bipolar C3, Cz, C4 channels of 2b; this is the
   only montage shared by all three datasets. `common22`: the 22 channels of 2a, used for PhysioNet and 2a
   only.
4. **Band-pass** 7-30 Hz (main analysis) or 0.5-30 Hz (wideband ablation), zero-phase FIR (MNE
   `firwin` design, Hamming window, transition bands chosen by MNE). Each recording run is filtered
   separately, so the filter never crosses the join of two runs (`keep_boundaries: true`). A
   zero-phase filter does not shift the signal in time but spreads it in both directions by up to
   half its length (Widmann et al. 2015, doi:10.1016/j.jneumeth.2014.08.002): 1.65 s kernel at
   7-30 Hz (about ±0.8 s), 6.6 s at 0.5-30 Hz (about ±3.3 s). Window boundaries are therefore not
   sharp. Every statement about *when* information appears (window ablation 5.3, time courses 5.6)
   is checked with a causal minimum-phase filter (`causal: true`), in which no later sample reaches an
   earlier one.
5. **Resampling** to 160 Hz (2a, 2b).
6. **Epochs** 0.5-4.0 s after the cue (560 samples). The ablation in Section 5.3 uses 0-4.0 s.
7. **Normalization** per channel by z-score over all epochs and time points of one subject and session
   (`zscore_subject_channel`). The statistics use no labels, but they come from the whole session of
   the test subject, so the evaluation is transductive with respect to unlabeled test data. Ablations
   (Section 6): no normalization, Euclidean alignment (He and Wu 2020, doi:10.1109/TBME.2019.2913914),
   and both z-score and alignment estimated only from the first 20 trials of the session (a label-free
   calibration that an online system could use).

No trials are rejected for artefacts (`reject_artifacts: false`). Preprocessed epochs are cached under a
key that includes the configuration, the preprocessing code and the versions of MNE, MOABB, NumPy and
SciPy (`scripts/run_unified.py`).

## 3. Evaluation protocols

The unit of analysis is the subject. A subject's trials are never split between training and test,
except in the within-subject session protocol, where training and test come from different sessions.

- **Session (within subject).** Train on the earlier sessions, test once on the later ones: 2a T → E,
  2b sessions 1-3 → 4-5 (the competition split; `src/eval/sessions.py`). Deep models select the best
  epoch on the last 15% of each class's training trials in recording order (one block at the end of the
  training sessions), not on random trials between the fitted ones, whose temporal neighbours would make
  the validation loss optimistic. Only these results may be compared with the competition.
- **Cross-subject within a dataset.** PhysioNet: 5 outer folds by subject (N-LNSO); 2a and 2b:
  leave-one-subject-out. Validation subjects for epoch selection: 15% of the training subjects (at least
  2 in 2a/2b), never test subjects (`src/eval/nlnso.py`).
- **Cross-dataset transfer.** Train on PhysioNet (15% of its subjects, at least 5, for validation), test
  on all subjects of 2a or of 2b.
- **Pooled.** PhysioNet, 2a and 2b together, 5 outer folds stratified by dataset, validation subjects
  drawn per dataset (`src/eval/unified.py`). Because 2b has 16 times more trials per subject than
  PhysioNet, a second variant caps training at 45 trials per subject (class-balanced).

Outer folds and validation subjects are fixed by a seed and identical across models and configurations,
so results pair by subject (`subject_uid`).

## 4. Models

- **CSP+LDA** (Ramoser et al. 2000, doi:10.1109/86.895946): MNE `CSP` with Ledoit-Wolf regularized
  covariances (doi:10.1016/S0047-259X(03)00096-4), log-variance features, 2 components for `bipolar3`
  and 4 for `common22`; linear discriminant analysis.
- **TS+LR** (Barachant et al. 2012, doi:10.1109/TBME.2011.2172210): OAS covariance estimates (Chen et al.
  2010, doi:10.1109/TSP.2010.2053029), projection to the Riemannian tangent space (pyRiemann), logistic
  regression (C = 1).
- **FBCSP** (Ang et al. 2008, doi:10.1109/IJCNN.2008.4634130; on BCI IV 2a/2b: Ang et al. 2012,
  doi:10.3389/fnins.2012.00039): per-trial zero-phase Butterworth filter bank (4 Hz bands, 8-32 Hz for
  the 7-30 Hz data, 4-40 Hz for the wide-band 0.5-30 Hz runs), CSP per band (6 components, or the number
  of channels if fewer), the 8 features with the highest mutual information with the class, shrinkage
  LDA. Feature selection without the original CSP-pair rule (MNE orders components by mutual information).
- **EEGNet** (Lawhern et al. 2018, doi:10.1088/1741-2552/aace8c): F1 = 8, D = 2, F2 = 16, temporal
  kernel 80 samples (0.5 s), dropout 0.5. Primary model of the confirmatory tests.
- **ShallowConvNet** (Schirrmeister et al. 2017, doi:10.1002/hbm.23730; braindecode `ShallowFBCSPNet`):
  40 temporal and 40 spatial filters, dropout 0.5.

Deep models (`src/eval/pipelines.py`): cross-entropy, Adam (learning rate 10⁻³, L2 weight decay 10⁻⁴),
batch 64, cosine learning-rate schedule over at most 50 epochs, early stopping after 10 epochs without a
lower validation loss, weights of the best epoch restored. Seeds 0-4 for every model; per-subject
accuracy is averaged over seeds before any statistics. Training can be made bit-reproducible on GPU
(`--deterministic`). Hyperparameters were not tuned in this study; they follow the original publications
and the earlier PhysioNet experiments of this project, which are exploratory (Section 7).

## 5. Ocular controls

**5.1 EOG-only classifier.** Features per trial: log-variance and mean of each EOG channel in the epoch
window after band-pass (0.5-30 Hz or 7-30 Hz); standardized logistic regression
(`src/eval/eog_control.py`). Evaluated in the session protocol and cross-subject (leave-one-subject-out,
features standardized per subject). Above-chance accuracy means that eye activity carries class
information that an EEG decoder could exploit.

**5.2 EOG regression ablation.** The same models with `none` and `regression_eog` (Section 2), at 7-30 Hz
and 0.5-30 Hz.

**5.3 Window ablation.** 0-4 s vs 0.5-4 s after the cue. In PhysioNet the target appears on the left or
right of the screen, so the first half second contains the visual response and the saccade towards the
target, both lateralized with the class. In 2a and 2b the cue is at the centre.

**5.4 Hands/feet control** (PhysioNet only, `scripts/run_hands_feet_control.py`). The same subjects,
hardware and pipeline on two tasks: left vs right fist (target left or right) and both fists vs both feet
(target top or bottom). A horizontal eye proxy, F7 - F8 averaged in 8 time bins with shrinkage LDA, and
the six frontal channels Fp1, Fp2, AF7, AF8, F7, F8 are compared with tangent space on the 22 channels
shared with 2a (`common22`, Fz to POz, mostly around the sensorimotor cortex); 0.5-4 Hz and 7-30 Hz, windows from 0 s and 0.5 s; 5-fold N-LNSO, chance 50% in both tasks. If
the frontal signal reflects horizontal gaze, the proxy should decode left/right much better than
hands/feet, while the motor-channel model decodes both. F7 and F8 also record frontal EEG and slow
cortical potentials, so a positive result supports the ocular explanation without proving it.

**5.5 EEG beyond EOG** (`scripts/eog_residual_test.py`, session protocol, binary 2a/2b). Accuracy
differences between models cannot say whether the EEG decoder uses information that the eye channels
do not carry. Per subject, on the test-session trials, the held-out probabilities of the EEG model
(mean over seeds) and of the EOG-only classifier (5.1, same split) are paired by trial and enter two
logistic regressions: y ~ logit(p_EOG) and y ~ logit(p_EOG) + logit(p_EEG). The likelihood-ratio
statistic is χ² with 1 df under "the EEG prediction adds nothing given the EOG prediction" (Wilks
1938, doi:10.1214/aoms/1177732360); subjects are independent, so the sum over subjects is χ² with as
many df under the global null. The reverse test (EOG given EEG) is reported too. Effect sizes: the
EEG coefficient and the deviance explained by the EEG term in bits per trial. Run for the EEG models
without and with EOG regression, at 7-30 Hz and 0.5-30 Hz. Caveats: the test is conditional on the
EOG-only classifier, so eye information that this classifier misses (e.g. features other than the
log-variance and mean of the EOG channels) can still appear as "EEG beyond EOG"; both regressions are
fitted on the same trials they evaluate (in-sample, as the LR test requires). Descriptive.

**5.6 Dreyer2023 (exploratory, `docs/paper/HYPOTHESES.md`).** 80 subjects of Dreyer et al. 2023
(Sci Data 10:580, doi:10.1038/s41597-023-02445-z), real EOG at one eye, arrow at the centre for 1.25 s
after the cue, then a feedback bar on the side of the task. Within subject, calibration runs 1-2 to
online runs 3-6. EOG-only classifier (5.1) on bipolar derivations VEOG = above - below and HEOG = side
- mean(above, below), which cancel the reference shared with the EEG; time course in windows of
0.25-1 s with the causal filter. EOG regression fails the quality check here (Section 2), so the
EEG-with-regression comparison is not interpreted; the conditional test 5.5 replaces it.

**5.7 Spatial patterns (exploratory, `scripts/spatial_patterns.py`).** Two linear decoders on every
EEG channel of the dataset (montage `all`: PhysioNet 64, 2a 22, Dreyer2023 27): shrinkage LDA on
the mean of each channel in 8 time bins (slow potentials, eye movements) and CSP (pyriemann, on
Ledoit-Wolf trial covariances) with log-variance and shrinkage LDA (rhythm power; Blankertz et al.
2008, doi:10.1109/MSP.2008.4408441). Activation patterns A = Cov(features) w, not the weights (Haufe
et al. 2014, NeuroImage 87:96-110, doi:10.1016/j.neuroimage.2013.10.067); for CSP the patterns of
the two most discriminative filters. Channel weight = mean |A| (over time bins / the two filters),
scaled to sum to 1. Fitted per subject and on all subjects at once (the cross-subject setting);
accuracy of the latter per subject by 5-fold subject-grouped CV, compared between conditions
(band 0.5-45 vs 7-30 Hz, window, no removal vs EOG regression in 2a / ICA in Dreyer2023) by paired
Wilcoxon. A frontal-share index fixed before the analysis (most anterior channels vs C3-C4) proved
insensitive to the lateral distribution of the eye signal and is not interpreted.

## 6. Statistics

Pre-specified before the runs (`docs/paper/HYPOTHESES.md`, `scripts/confirmatory_tests.py`): four
hypotheses tested with six one-sided tests, Holm-adjusted together, α = 0.05.

| | Hypothesis | Test |
|---|---|---|
| H1 | EOG-only accuracy above chance (cross-subject, 0.5-30 Hz), 2a and 2b | Wilcoxon signed-rank vs 0.5 |
| H2 | EOG regression lowers EEGNet accuracy (session protocol, 7-30 Hz), 2a and 2b | paired Wilcoxon, none > regression |
| H3 | Removing 0-0.5 s costs more in PhysioNet than in 2a/2b (cross-subject, EEGNet) | Mann-Whitney U on per-subject drops |
| H4 | F7 - F8 proxy decodes left/right better than hands/feet (0.5-4 Hz, 0-4 s) | paired Wilcoxon |

Effect sizes: mean difference in accuracy with a 95% confidence interval (t interval over subjects;
Welch interval in H3) and the rank-biserial correlation (Kerby 2014, doi:10.2466/11.IT.3.1). With 9
subjects the smallest attainable one-sided p is 1/512, so H1 and H2 can reach significance only if the
effect appears in nearly every subject; non-significance is reported with the interval, not as absence
of an effect.

All other comparisons (normalization and alignment, models, transfer, pooled, wideband, exclusion
list, two vs four classes) are descriptive: mean accuracy with a 95% interval over subjects (t interval
below 30 subjects, percentile bootstrap with 10,000 resamples above), and, for orientation only,
two-sided paired Wilcoxon tests Holm-adjusted within one comparison table (`scripts/compare_unified.py`).
Per subject we report whether accuracy exceeds the binomial chance threshold for that subject's number of
test trials (α = 0.05; Combrisson and Jerbi 2015, doi:10.1016/j.jneumeth.2015.01.010), rounding the
seed-averaged number of correct trials down. Binary and four-class results are compared through the
information transfer rate (Wolpaw et al. 2002, doi:10.1016/S1388-2457(02)00057-3), reported both as the
mean of per-subject values (set to zero at or below chance) and as the rate of the mean accuracy, and
through Cohen's kappa.

Sensitivity analyses: the PhysioNet exclusion list (none, i.e. adding subject 89; and an extended list
that also drops 38, 104 and 106) with CSP+LDA and TS+LR.

## 7. Exploratory history and reproducibility

The analysis window, band and channel set were chosen after looking at cross-subject results on
PhysioNet (the earlier experiments of this project, `docs/results.md`), and classical models on 2a/2b
were previewed. These results are exploratory. The configuration, the hypotheses and the analysis code
were then frozen (git tag `paper-frozen-v1`); the runs reported as confirmatory were started from this
tag with unmodified code, which the run script enforces and records in each run's metadata
(`run_meta.json`: commit, tag, package versions, code hash). Exact package versions are pinned in
`requirements-paper.txt`; software: MNE-Python (Gramfort et al. 2013, doi:10.3389/fnins.2013.00267),
pyRiemann, braindecode, scikit-learn, PyTorch. The EOG regression uses a private MNE helper, so the MNE
version is pinned and checked before every run.

**[after runs]** Hardware, total compute time, failed or repeated steps (`status.tsv`), any deviation from
the frozen plan (a later `paper-frozen-v2` tag with its reason).
