"""Stieger et al. 2021 (Sci Data 8:98, doi:10.1038/s41597-021-00883-1): cue-period epochs.

Online cursor control, 62 EEG channels, no EOG. Each trial in the files starts when the target
appears at the edge of the screen (-2 s); the cursor appears and starts moving at 0 s, driven online
by alpha power over C3/C4. Trials are stored one after another without the inter-trial interval, so
filtering across trials is not possible; this loader therefore cuts epochs per trial and does not
use ``load_dataset`` (whose band-pass runs on continuous recordings). Plan: docs/paper/HYPOTHESES.md
(Stieger2021). Download and file parsing come from MOABB (``Stieger2021.data_path``,
``_load_container``); channel names and bad-channel handling follow MOABB's loader.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.normalization import normalize_subject
from src.datasets.contract import UnifiedData

N_SUBJECTS = 62
# block (TrialData.tasknumber) -> target numbers in class order (y = 0, 1)
TASKS = {"left_right": (1, (2, 1)),       # target 2 left, 1 right
         "up_down": (2, (3, 4))}          # target 3 up (both hands), 4 down (rest)
CLASS_NAMES = {"left_right": ("left_hand", "right_hand"), "up_down": ("both_hands", "rest")}
BASELINE_S = 0.1          # mean of the first 0.1 s after target onset, before any saccade


def _channel_names(container) -> list[str]:
    return [c.replace("Z", "z").replace("FP", "Fp") for c in container.chaninfo.label.tolist()]


def _bads(container, names: list[str]) -> list[str]:
    nc = container.chaninfo.noisechan
    idx = [nc] if isinstance(nc, (int, np.integer)) else (list(nc) if isinstance(nc, np.ndarray)
                                                           else [])
    return [names[int(i) - 1] for i in idx]                  # MATLAB 1-based, as in MOABB


def subject_epochs(subject: int, session: int = 1, sfreq: float = 160.0,
                   window: tuple[float, float] = (-2.0, 0.0)) -> dict[str, tuple]:
    """{task: (X volts (trials, channels, times), y, channel names)} for one subject's session.

    Artefact-free trials (``artifact == 0``) of the left/right and up/down blocks; samples
    ``window`` relative to cursor onset (target onset = -2 s); bad channels interpolated; baseline =
    mean of the first ``BASELINE_S`` of the trial; resampled to ``sfreq``.
    """
    import mne
    from moabb.datasets import Stieger2021

    ds = Stieger2021(sessions=[session])
    files = ds.data_path(subject)
    if len(files) != 1:
        raise FileNotFoundError(f"Stieger2021 subject {subject} session {session}: {files}")
    c = Stieger2021._load_container(files[0])
    srate = int(c.SRATE)
    names = _channel_names(c)
    keep = np.isin(names, mne.channels.make_standard_montage("standard_1005").ch_names)
    names_k = [n for n, k in zip(names, keep) if k]
    i0, i1 = (int(round((t + 2.0) * srate)) for t in window)   # file time 0 = sample 2 * srate
    out = {}
    for task, (number, targets) in TASKS.items():
        xs, ys = [], []
        for i, td in enumerate(c.TrialData):
            if td.tasknumber != number or td.artifact != 0 or td.targetnumber not in targets:
                continue
            assert c.time[i][2 * srate] == 0, "file layout: cursor onset at sample 2 * SRATE"
            x = c.data[i][keep, i0:i1] * 1e-6                    # microvolts -> volts
            xs.append(x - x[:, :int(BASELINE_S * srate)].mean(1, keepdims=True))
            ys.append(targets.index(td.targetnumber))
        info = mne.create_info(names_k, srate, "eeg")
        ep = mne.EpochsArray(np.stack(xs), info, verbose=False)
        ep.set_montage("standard_1005")
        ep.info["bads"] = [b for b in _bads(c, names) if b in names_k]
        if ep.info["bads"]:
            ep.interpolate_bads(reset_bads=True, verbose=False)
        ep.resample(sfreq, verbose=False)
        out[task] = (ep.get_data().astype(np.float32), np.array(ys, np.int64), names_k)
    return out


def load_stieger2021(subjects=None, session: int = 1, sfreq: float = 160.0,
                     window: tuple[float, float] = (-2.0, 0.0)) -> dict[str, UnifiedData]:
    """{task: UnifiedData} over subjects; z-score per subject and channel (label-free)."""
    subjects = subjects or range(1, N_SUBJECTS + 1)
    parts: dict[str, list] = {t: [] for t in TASKS}
    for s in subjects:
        for task, (X, y, ch) in subject_epochs(s, session, sfreq, window).items():
            parts[task].append((s, normalize_subject(X, "zscore_subject_channel"), y, ch))
    out = {}
    for task, rows in parts.items():
        ch = rows[0][3]
        assert all(r[3] == ch for r in rows), "channel sets differ between subjects"
        X = np.concatenate([r[1] for r in rows]).astype(np.float32)
        y = np.concatenate([r[2] for r in rows])
        meta = pd.DataFrame({"subject": np.concatenate([[r[0]] * len(r[2]) for r in rows]),
                             "session": str(session), "dataset": "stieger2021",
                             "run": "", "artifact_flag": False})
        meta["subject_uid"] = [f"stieger2021:{s:02d}" for s in meta.subject]
        meta["trial"] = meta.groupby("subject").cumcount()
        out[task] = UnifiedData(X, y, meta, dict(
            dataset="stieger2021", channels=ch, sfreq=sfreq, window=window,
            class_names=list(CLASS_NAMES[task]), baseline=f"first {BASELINE_S} s of the trial",
            session=session))
    return out
