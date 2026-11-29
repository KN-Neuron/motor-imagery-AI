# Datasets: facts verified on real files

Checked 2026-11-29 on subject 3 of BCI IV 2a (BNCI2014_001) and 2b (BNCI2014_004), MOABB 1.7.2,
MNE 1.13.2, Python 3.13. Files come from MOABB (MNE-bnci-data / NEMAR mirror) and are never committed:
BNCI data is CC BY-ND 4.0. Set `MNE_DATA` to a directory outside the repository.

## What MOABB returns and what it drops

| | BCI IV 2a | BCI IV 2b |
|---|---|---|
| MOABB sessions | `0train`, `1test`, 6 runs each | `0train`..`2train`, `3test`, `4test`, 1 run each |
| Runs in the `.mat` file | 9 per session (3 EOG calibration runs + 6 trial runs) | 3 (T) or 2 (E), all with trials |
| EOG calibration blocks | **dropped by MOABB**, present in `.mat` (runs 0-2: 95 s, 135 s, 87 s for A03T) | none for subject 3 |
| Per-trial artifact flags | **dropped by MOABB** (only `raw.info["description"]`: "Artifacts: 3/48 trials"), present in `.mat` as `run.artifacts` | same (e.g. B03T run 0: 30/120 flagged) |
| Channels | 22 EEG + 3 EOG (EOG1..3) + STI; 22 names: Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz | 3 EEG (C3, Cz, C4, bipolar) + 3 EOG + STI |
| sfreq | 250 Hz | 250 Hz |
| Units | volts (MOABB converts from uV); median channel std 9.9 uV (EEG), 7.1 uV (EOG) | EEG 6.1 uV, EOG 51 uV (subject 3) |
| NaN | none | none |
| `raw.info` filter | highpass 0.0, lowpass 125.0 (the hardware 0.5-100 Hz band is NOT recorded) | same |
| Trials | 48 per run, 12 per class (L, R, feet, tongue) | 120/120/160 (T), 160/160 (E), L/R balanced |
| Montage | `standard_1005` set by MOABB (deprecated name in MNE 1.13, FutureWarning) | |

Consequence: the adapter for BNCI uses MOABB to download and for the trial runs, and a thin
`scipy.io.loadmat` reader on the same files for calibration blocks and artifact flags
(decision confirmed by the project owner).

## Cue timing (verified)

* `.mat` `run.trial` is the trial START (A03T run 3: 1.004 s, 9.016 s; trial period 8.03 s).
* MOABB annotation onset is the CUE: 3.004 s in 2a (= trial start + 2 s), duration 4 s;
  in 2b 214.396 s vs trial start 211.4 s (= +3 s), duration 4.5 s.
* The unified pipeline therefore treats annotation onset as cue time (t = 0) for every dataset.
  The motor-imagery period lasts 4 s (2a) and 4.5 s (2b); the default window 0.5-4.0 s after cue fits in both.

## PhysioNet EEGMMIDB

Not re-downloaded here: loader stays `src/data/loading.py`. 64 monopolar channels (names like `C3..`),
160 Hz (subjects 88, 92, 100 at 128 Hz), no EOG, cue = T1 (left) / T2 (right) in runs 4, 8, 12.

## Differences that cannot be removed

* reference (2a: left mastoid; 2b: bipolar; PhysioNet: ear/mastoid average per the dataset description, to be confirmed),
* montage: 2b is only C3/Cz/C4 bipolar; `bipolar3` for the other sets is an APPROXIMATION
  (FC3-CP3, FCz-CPz, FC4-CP4; 2b electrode spacing varied between subjects),
* PhysioNet has no EOG; `regression_proxy` regresses on frontal EEG, which contains brain signal,
  so it is NOT the same method as `regression_eog`,
* cue protocol (timing, imagery duration, feedback vs none).
