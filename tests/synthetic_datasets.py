"""Synthetic stand-ins for PhysioNet / BCI IV 2a / BCI IV 2b returned as ``RawRecord`` (no network).

EOG channels carry a KNOWN mixture into EEG: eeg[c] += MIX[c] * eog (volts), so tests can check
that removal works. Annotation onset == cue, descriptions are canonical class names.
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd

from src.datasets.contract import PROXY_CHANNELS, RawRecord

A2_EEG = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
          "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
PN_EXTRA = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "Fpz", "Oz", "O1", "O2"]
PN_EEG = list(dict.fromkeys(A2_EEG + list(PROXY_CHANNELS) + PN_EXTRA))
SPEC = {  # sfreq, cue spacing (s), eeg channels, has eog, classes cycled
    "physionet": (160.0, 8.0, PN_EEG, False, ["left_hand", "right_hand"]),
    "bci_iv_2a": (250.0, 8.0, A2_EEG, True, ["left_hand", "right_hand", "feet", "tongue"]),
    "bci_iv_2b": (250.0, 9.0, ["C3", "Cz", "C4"], True, ["left_hand", "right_hand"]),
}
FIRST_CUE = 3.0
EOG_NAMES = ["EOG1", "EOG2", "EOG3"]


def mixture(n_eeg: int, seed: int = 123) -> np.ndarray:
    """(n_eeg, 3) known EOG -> EEG coefficients."""
    return np.random.RandomState(seed).uniform(0.1, 0.5, size=(n_eeg, 3))


def _eog(rng, n, sfreq):
    t = np.arange(n) / sfreq
    slow = np.stack([np.sin(2 * np.pi * f * t + p) for f, p in ((0.3, 0.0), (0.5, 1.0), (0.2, 2.0))])
    return 5e-5 * (slow + 0.3 * rng.randn(3, n))


def make_record(dataset: str, subject: int = 1, session: str = "0", n_trials: int = 8,
                seed: int = 0, impulse_at: float | None = None, calibration_s: float = 40.0) -> RawRecord:
    """``impulse_at``: seconds after cue where a 1 mV spike is added to the first of FC3 / C3 (cue test)."""
    sfreq, gap, eeg, has_eog, classes = SPEC[dataset]
    rng = np.random.RandomState(seed + subject)
    n = int(sfreq * (FIRST_CUE + gap * n_trials + 4))
    data = 1e-5 * rng.randn(len(eeg), n)
    names, types = list(eeg), ["eeg"] * len(eeg)
    if has_eog:
        eog = _eog(rng, n, sfreq)
        data = data + mixture(len(eeg)) @ eog
        data = np.vstack([data, eog])
        names += EOG_NAMES
        types += ["eog"] * 3
    cues = FIRST_CUE + gap * np.arange(n_trials)
    desc = [classes[i % len(classes)] for i in range(n_trials)]
    if impulse_at is not None:
        row = names.index("FC3" if "FC3" in names else "C3")
        for c in cues:
            data[row, int(round((c + impulse_at) * sfreq))] += 1e-3
    raw = mne.io.RawArray(data, mne.create_info(names, sfreq, types), verbose=False)
    raw.set_annotations(mne.Annotations(cues, [4.0] * n_trials, desc))
    cal = None
    if has_eog and dataset == "bci_iv_2a":
        m = int(sfreq * calibration_s)
        ce = _eog(rng, m, sfreq)
        cal_data = np.vstack([1e-5 * rng.randn(len(eeg), m) + mixture(len(eeg)) @ ce, ce])
        cal = mne.io.RawArray(cal_data, mne.create_info(names, sfreq, types), verbose=False)
    trials = pd.DataFrame({"run": [str(i // 4) for i in range(n_trials)], "trial": np.arange(n_trials),
                           "artifact": [i == 1 for i in range(n_trials)]})
    return RawRecord(dataset, subject, session, raw, trials, cal, source="synthetic",
                     origin=f"synthetic generator ({dataset}, seed={seed + subject})")


def adapter_for(dataset: str, subjects=(1, 2), sessions=None, **kw):
    """``sessions``, e.g. ("T", "E"): one record per (subject, session), each with its own noise."""
    if sessions is None:
        return lambda cfg: [make_record(dataset, s, **kw) for s in subjects]
    seed = kw.pop("seed", 0)
    return lambda cfg: [make_record(dataset, s, session=str(ses), seed=seed + 100 * i, **kw)
                        for s in subjects for i, ses in enumerate(sessions)]
