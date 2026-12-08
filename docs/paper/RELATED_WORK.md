# Related work (draft, 2026-12-02)

Draft for a paper whose contribution is a critical re-evaluation: which published motor-imagery
numbers survive a leak-free, artefact-controlled evaluation. Rules used here:

- Every statement about another paper is what that paper itself states, read in its own text
  (arXiv, publisher page or PMC) on 2026-12-02. Where only an abstract or a secondary description was
  available, this is marked. DOIs confirmed in Crossref.
- We criticize procedures, not people. A missing description of the split is reported as missing, not
  as a leak. "Our replication" refers to `docs/results.md`, Section 5.
- Status column: **read** = the relevant section was read in the paper; **abstract** = only the
  abstract; **secondary** = only another paper's description of it.

## 1. Leakage and evaluation errors in EEG machine learning

Data leakage is a recognized cause of irreproducible ML results across sciences. Kapoor and Narayanan
(2023, Patterns, doi:10.1016/j.patter.2023.100804; arXiv 2207.07048, **read**) collect reviews that
found leakage in 329 papers across 17 fields and give a taxonomy of eight types. Three apply directly to
EEG decoding: pre-processing (including over/under-sampling) fitted on training and test data together
(L1.2), duplicates across the split (L1.4) and non-independence between training and test samples,
such as the same patients in both sets (L3.2).

For EEG specifically:

- **Subject-mixing splits.** Brookshire et al. (2024, Front Neurosci, doi:10.3389/fnins.2024.1373515,
  **read**) show that splitting segments instead of subjects inflates accuracy on unseen subjects: 99.8%
  vs 53.0% for Alzheimer's disease detection and 79.1% vs 65.1% for seizures. In their review only 17 of
  63 deep-learning EEG papers (27%) unambiguously avoided subject-level leakage. Kamrud et al. (2021,
  Sensors, doi:10.3390/s21093225, **read**) report that improper partitioning underestimates the error of
  cross-participant models by 35% to 3900% (e.g. schizophrenia 0.99 vs about 0.50 with held-out
  participants).
- **Unclear or non-nested validation.** Roy et al. (2019, J Neural Eng, doi:10.1088/1741-2552/ab260c,
  **read**, partly from the arXiv HTML) reviewed 156 deep-learning EEG papers: most would be hard or
  impossible to reproduce, about 7% shared both data and code, and only 22 of 108 inter-subject studies
  used leave-N- or leave-one-subject-out. Del Pup et al. (2025, arXiv 2505.13021, **abstract**; journal
  version not found) compare cross-validation schemes over more than 100,000 trained models and find
  subject-based, nested schemes (N-LNSO) the most reliable; non-nested schemes are prone to leakage.
- **Temporal correlation.** Li et al. (2021, IEEE TPAMI, doi:10.1109/TPAMI.2020.2973153; arXiv 1812.07697,
  **read**, arXiv v1) show that a block design lets classifiers decode block-level temporal correlation
  instead of the stimulus: near-perfect accuracy on a published visual dataset drops to chance when test
  trials come from blocks not seen in training. The same mechanism applies when windows or crops of one
  trial, or neighbouring trials of one run, fall on both sides of a split.
- **Small samples.** Varoquaux (2018, NeuroImage, doi:10.1016/j.neuroimage.2017.06.061; arXiv 1706.07581,
  **abstract**): with about 100 samples the error bar of cross-validated accuracy is around ±10%, and the
  standard error across folds underestimates it. Combrisson and Jerbi (2015, J Neurosci Methods,
  doi:10.1016/j.jneumeth.2015.01.010) give the binomial threshold that the theoretical chance level hides.

Our evaluation follows these recommendations: subject-level nested splits (N-LNSO, LOSO), session-level
splits within subject, per-subject statistics and pre-registered hypotheses (Methods).

## 2. Published results on PhysioNet EEGMMIDB motor imagery

EEGMMIDB (Schalk et al. 2004, doi:10.1109/TBME.2004.827072) is the largest public motor-imagery dataset
used in deep-learning papers. In the left/right runs the target appears on the left or right side of the
screen, and the dataset has no EOG channel. Table 1 lists frequently cited earlier results (2018-2025)
with what each paper states about the split and about ocular activity; Section 2.1 covers 2024-2026.

**Table 1.** Published PhysioNet MI results (L/R = left vs right fist imagery).

| Paper | Task, subjects | Split as stated | Window, filter, ocular handling | Reported | Status |
|---|---|---|---|---|---|
| Dose et al. 2018, Expert Syst Appl, doi:10.1016/j.eswa.2018.08.031 | 2/3/4 classes, 105 | 5-fold across subjects (per Wang et al.) | not read | 80.38% (2 classes, global) | secondary |
| Wang X. et al. 2020, IEEE MeMeA, doi:10.1109/MeMeA49120.2020.9137134 (arXiv 2004.00077) | 2/3/4 classes, 105 | 5-fold CV across subjects, "unseen 1/5 of the subjects" | 0-3 s after cue, 64 channels, no band-pass stated, no ocular handling; eye movements not discussed | 82.43% (2 classes, global) | read |
| Chowdhury et al. 2023, Sensors, doi:10.3390/s23187908 | L/R, 103 | random 70/10/20 split of 0.5 s windows pooled over all subjects | 2-60 Hz band-pass, no ocular handling stated | 87.8% (imagery), described as cross-subject | read |
| Hou et al. 2024, IEEE TNNLS, doi:10.1109/TNNLS.2022.3202569 (GCNs-Net; arXiv 2006.08924) | 4 classes, up to 100 | "subject-dependent", random 90/10, every time point a sample; grouping by trial not stated | not stated | 93.06% (subject level), 88.57% (group level, split unclear) | read (part from summary) |
| Bouchane et al. 2025, Sensors, doi:10.3390/s25051399 | 5 classes incl. rest, 103 | not described in the text we could read; SMOTE applied, its position relative to the split not stated | 4 s segments, channel pairs treated as independent instances | up to 99.86% per class | read (part from summary) |

What these results have in common:

1. **Splits that keep the same subject, trial or window on both sides.** Chowdhury et al. split windows
   at random over the pooled data of all subjects, so trials and subjects appear in training and test, yet
   the result is presented as cross-subject. Hou et al. state a subject-dependent split with single time
   points as samples. In such settings the Li et al. mechanism (temporal correlation within a trial)
   alone can produce high accuracy. Our replication of the Bouchane et al. setup reaches 80.2% balanced
   accuracy only with random instance splits; when the six channel pairs of one window stay on one side
   it falls to 20.9% (chance 20%), and by subject to 20.7%. The paper does not state its split, so this
   shows that such numbers require a leaking split, not that its split leaked.
2. **Honest splits with an uncontrolled ocular confound.** Dose et al. and Wang et al. use subject-level
   splits, which we consider correct, and report about 80-82% for left vs right. Wang et al. classify the
   first 3 s after the cue with all 64 channels and no stated high-pass filter or ocular correction, the
   setting in which the target's lateral position can drive gaze. In our experiments a comparable
   configuration (64 channels, 0.5-45 Hz, 0-4 s, EEGNet) gives 83.5% under N-LNSO, but two frontal channels below 4 Hz (F7, F8) alone give
   81.3%, and removing the frontal signal by regression lowers motor-channel accuracy to about 69%
   (`docs/results.md`, Sections 1-2). The split is not the problem here; the features are.

### 2.1 Recent work (2024-2026)

The same patterns persist in recent papers, including large foundation models. Table 2 lists work from
2024-2026 on PhysioNet and BCI IV 2a/2b, read in the papers on 2026-12-02 (PDF text or arXiv HTML;
"summary" = details from an automatic summary of the unread part of a long page, to be re-checked).

**Table 2.** Recent results. SI = subject-independent (test subjects unseen), SD = subject-dependent.

| Paper | Data, task | Split as stated | Window, filter, ocular handling | Reported |
|---|---|---|---|---|
| Hwaidi and Ghanem 2026, NeuroImage 328, doi:10.1016/j.neuroimage.2026.121816 (arXiv 2508.16179) | PhysioNet, 4 classes, subjects S1-S10 only | SD: per subject 10-fold CV on 84 trials (76 train, 8 test), 9 samples per trial | ICA used to isolate mu/beta, 5 electrode pairs; no ocular handling | 98.63% (MiniRocket), 98.06% (CNN-LSTM) |
| Lim et al. 2025, IEEE Access 13, doi:10.1109/ACCESS.2025.3627419 (AGTCNet, arXiv 2506.21338) | PhysioNet 103 subjects, 2 and 4 classes; 2a 4 classes | SI: PhysioNet non-random 5-fold by subject, 2a LOSO; SD: fine-tuning on held-out sessions/runs | PhysioNet 0-4 s, 64 channels, scaling and common average reference only, no band-pass; 2a EOG excluded; eye movements not discussed | PhysioNet SI 85.22% (2 classes), 64.14% (4 classes); 2a SI 66.82% |
| Wang J. et al. 2025, ICLR (CBraMod, arXiv 2412.07236) | PhysioNet-MI 4 classes; 2a 4 classes (appendix, summary) | SI: PhysioNet subjects 1-70 / 71-89 / 90-109 (train/val/test); 2a subjects 1-5 / 6-7 / 8-9 (summary) | 4 s, 64 channels, resampled to 200 Hz, no band-pass stated for PhysioNet; no ocular handling | PhysioNet balanced acc. 0.642; 2a 0.514 (summary) |
| CSBrain 2025 (arXiv 2506.23075) | same downstream sets as CBraMod | same subject splits (summary) | same; no ocular handling | PhysioNet 0.630; 2a 0.566 (summary) |
| Kommineni et al. 2026 (arXiv 2605.28563) | PhysioNet-MI and 2a, 4 classes | SI: 5-fold by subject (PhysioNet), LOSO (2a) | supervised models band-passed; foundation models as in their papers | foundation models on par with or below supervised baselines (EEGNeX 65.6% vs CBraMod 64.0% balanced acc. on PhysioNet) |
| Jiang M. et al. 2025 (LEAF, arXiv 2509.24302) | 2a, 4 classes | SI: A01-A07 train/val, A08-A09 test (summary) | 2-6 s of the trial, 0.3-40 Hz, EOG excluded (summary) | balanced acc. 0.638 (EEGNet 0.637) |
| Liao and Wang 2024 (EEGEncoder, arXiv 2404.14869) | 2a, 4 classes | SD: one session train, the other test, per subject | 0.5-100 Hz, standard scaler (fit not specified), EOG not mentioned | 86.5% (our mean of their per-subject table) |
| Habashi et al. 2025 (TFOC-Net, arXiv 2507.02510) | 2a, 2b, BCI IV-1 | SI: LOSO | C3, Cz, C4 only; ocular handling not found in text | 2a 65.96%, 2b 80.22% |
| Manivannan and Lakshminarayan 2025 (arXiv 2511.18940) | 2a, 2b | SI: LOSO, unlabeled target statistics for alignment | 0.5-3.5 s, EOG discarded, no ICA (summary) | 2a 56.1%, 2b about 60% |
| Chen and Chen 2026 (arXiv 2611.39636, CTNet + GRN) | 2a, 2b | SD: session T to E per subject; standardizer fitted on training trials only | 4 s from cue; EOG not mentioned | 2a 76.5-76.7%, 2b 85.7%; no gain from the proposed change |

What changed and what did not:

1. **Within-subject, few-subject results above 95% are still published in high-impact venues.** Hwaidi
   and Ghanem (NeuroImage 2026) report 98.6% on four classes using 10 of 109 PhysioNet subjects and a
   within-subject split. Trials are split as wholes, so this is not a window leak, but the subject
   selection and the absence of any ocular control make the number incomparable with subject-independent
   results and uninformative about motor imagery.
2. **Subject-independent evaluation is now common, the ocular confound is still not controlled.** AGTCNet
   reports 85.2% for left vs right on PhysioNet with unseen subjects, using the full 0-4 s window,
   all 64 channels (including Fp and AF) and no high-pass filter: the configuration in which our F7/F8
   below 4 Hz alone reach 81.3%. The foundation models CBraMod and CSBrain use PhysioNet-MI with
   held-out subjects but likewise without band-pass or ocular controls on 64 channels. None of these
   papers discusses eye movements, although in PhysioNet the target appears left or right.
3. **On 2a/2b the EOG channels are dropped, never used as a control.** All recent 2a/2b papers above
   exclude or ignore the EOG channels; none reports how well the EOG alone predicts the class, which is
   what H1 of our study measures.
4. **Small test sets.** Several foundation-model benchmarks test on two 2a subjects (8 and 9). With nine
   subjects even LOSO gives wide intervals (Varoquaux 2018); a two-subject test set cannot support
   ranking claims of one to two points.
5. **Gains of new architectures are small once the evaluation is strict.** Kommineni et al. (2026) find
   foundation models on par with or below compact supervised models on PhysioNet-MI and 2a, and Chen and
   Chen (2026) find no detectable gain from their architectural change under a strict protocol.

We found no peer-reviewed study that quantifies ocular contribution to EEGMMIDB motor-imagery accuracy
(PubMed queries on EEGMMIDB/PhysioNet with ocular or eye-movement artefacts returned no results on
2026-12-02; a negative search is not proof of absence). Independent, non-peer-reviewed reproductions
on GitHub report similar observations (leak-free accuracy near the low 60s, SMOTE before cross-validation
explaining a reported 92%); we do not cite them as evidence.

## 3. Non-neural signals in motor-imagery BCI

Eye and muscle activity overlaps the EEG in time and frequency and can correlate with the task.
Fatourechi et al. (2007, Clin Neurophysiol, doi:10.1016/j.clinph.2006.10.019) surveyed how BCI studies
handle EMG and EOG (not read beyond metadata; numbers to be checked before citing). Goncharova et al.
(2003, Clin Neurophysiol, doi:10.1016/S1388-2457(03)00093-2) characterize EMG contamination of the EEG
(metadata only). Regression-based ocular correction goes back to Gratton et al. (1983,
doi:10.1016/0013-4694(83)90135-9) and Croft and Barry (2000, doi:10.1016/S0987-7053(00)00055-1).

For cue-locked eye activity in MI datasets the evidence is thin. Kapitonova and Ball (2024, arXiv
2501.01451, **read**) show EOG-channel ERPs in BCI Competition IV 2a and interpret them (through an LLM
assistant) as a blink-saccade towards the tip of the arrow cue; this is a qualitative reading of one
plot, not a test. Tarara et al. (2025, Front Neuroinform, doi:10.3389/fninf.2025.1625279, **read**, partly
from summary) report from participant interviews that gaze shifts may have affected an Emotiv MI
classifier. The BCI IV 2a description states that the EOG channels are provided for artefact removal and must not
be used for classification (Brunner et al. 2008, competition description; Tangermann et al. 2012,
doi:10.3389/fnins.2012.00055); whether the EEG still carries cue-locked ocular
activity after the competition's preprocessing has, to our knowledge, not been tested. Our EOG-only
control and EOG-regression ablation (hypotheses H1, H2) address exactly this.

## 4. Benchmarks and transfer that we build on

- MOABB (Jayaram and Barachant 2018, doi:10.1088/1741-2552/aadea0) and its large reproducibility study
  (Chevallier et al. 2024, arXiv 2404.15319) standardize within-session, cross-session and
  cross-subject evaluation across public datasets.
- Alignment for cross-subject transfer: Euclidean alignment (He and Wu 2020,
  doi:10.1109/TBME.2019.2913914), Riemannian re-centering (Zanini et al. 2018,
  doi:10.1109/TBME.2017.2742541), and its evaluation with deep networks (Junqueira et al. 2024,
  doi:10.1088/1741-2552/ad4f18). Cross-dataset variability: Xu et al. 2020, doi:10.3389/fnhum.2020.00103.
  (Metadata verified; content to be re-read before citing specific numbers.)

## 5. Positioning (draft paragraph)

Methodological critiques of EEG decoding so far concern the split (Brookshire et al. 2024; Kamrud et al.
2021; Del Pup et al. 2025) or the design (Li et al. 2021). Motor-imagery results on PhysioNet show both
problems, but also a third one that a correct split does not fix: a task-correlated ocular signal in a
dataset without EOG. Recent subject-independent work, including EEG foundation models (CBraMod,
CSBrain) and AGTCNet, still evaluates on PhysioNet without any ocular control, and recent 2a/2b work
discards the EOG channels instead of using them as a control. We (i) re-evaluate PhysioNet with nested subject-level splits and show how much of
the classic ~80% comes from frontal low-frequency activity; (ii) test the same question on BCI IV 2a/2b,
which record EOG and use a central cue, with pre-registered hypotheses; and (iii) add a within-dataset
natural control (left/right vs hands/feet targets) that no previous study has used for this purpose to
our knowledge.

## 6. To verify before submission

- Table 2 rows marked "summary" (CBraMod, CSBrain, LEAF, Manivannan and Lakshminarayan): re-read the
  appendices verbatim. TFOC-Net and AGTCNet: confirm the window and filter of 2a in the PDF.
- Not read at all (publisher blocked): Sci Rep 2025, doi to be checked, "Motor imagery EEG signal
  classification using novel deep learning algorithm" (94.1% on PhysioNet); Applied Soft Computing 2024,
  "Motor Imagery EEG signals classification using a Transformer-GCN approach" (97.43% subject level);
  "Physiology-Guided Spiking Neural Networks for EEG Motor-Imagery Recognition" (PubMed 43092736).

- Dose et al. 2018: read the full text (split, window, filter); currently only Wang et al.'s description.
- Hou et al. 2020, J Neural Eng, doi:10.1088/1741-2552/ab4af6 (scout ESI + CNN; up to 94.5% on PhysioNet
  per GCNs-Net): full text not read, split unknown.
- Sultan et al. 2025, IEEE Access 13:83650, doi:10.1109/ACCESS.2025.3567908 (TransNN-MHA): a third-party
  reproduction claims SMOTE before cross-validation; the paper itself could not be read. Do not cite the
  claim until checked in the paper.
- Fatourechi et al. 2007: read the abstract for the share of studies handling artefacts.
- Del Pup et al. 2025: journal version.
- Li et al.: the TPAMI version (we read arXiv v1, titled differently).
- Hou et al. GCNs-Net: grouping of time-point samples by trial (second half of the text read only through
  a summary).
