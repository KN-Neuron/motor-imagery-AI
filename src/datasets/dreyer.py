"""Dreyer2023 adapter (Dreyer et al. 2023, Sci Data 10:580, doi:10.1038/s41597-023-02445-z).

MOABB downloads the BIDS files (``moabb.datasets.Dreyer2023``, data under MNE_DATA). 87 subjects,
27 EEG channels referenced to the left earlobe, 3 EOG electrodes around one eye (below, above,
on the side; right eye in dataset A, left eye in dataset B), g.USBamp at 512 Hz without hardware
filters. Six runs of 40 trials (20 left, 20 right hand):

- runs 1-2 ``acquisition``: sham feedback, the bar appears on the side of the instructed task;
- runs 3-6 ``online``: feedback from the classifier, positive only.

Trial: green cross at -3 s, beep at -1 s, red arrow at the centre at 0 s (the cue annotation here,
GDF 769/770) for 1.25 s, feedback bar from 1.25 s to 5 s. So up to 1.25 s after the cue the visual
input is central (as in BCI IV 2a/2b); after that it is lateral and tied to the class.

EOG electrodes are referenced to the left earlobe like the EEG. ``eog_derivation="bipolar"``
replaces them with VEOG = EOG2 - EOG1 (above - below) and HEOG = EOG3 - (EOG1 + EOG2) / 2 (side
electrode against the vertical pair), which cancel the shared reference.

One record per (subject, run group): session ``acquisition`` (runs 1-2) and ``online`` (runs
3-6), the calibration-then-use split of the original experiment. EMG channels are dropped.
The authors flag A04, A09, A17, A29, A41, B78, B79 as noisy or faulty for neurophysiological
analyses (``DREYER_FLAGGED``, global MOABB subject numbers); A59 has no runs 5-6.
"""

from __future__ import annotations

import logging
from collections import Counter

import mne
import numpy as np
import pandas as pd

from src.datasets.contract import DatasetConfig, RawRecord
from src.logging_ui import effective_source, set_data_source

N_SUBJECTS = 87
DREYER_FLAGGED = (4, 9, 17, 29, 41, 78, 79)
CUE_CLASSES = ("left_hand", "right_hand")
logger = logging.getLogger(__name__)


def _session_of(run_name: str) -> str:
    return "acquisition" if "acquisition" in run_name else "online"


def bipolar_eog(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """EOG1-3 (below, above, side of one eye) -> VEOG, HEOG; EEG unchanged."""
    e1, e2, e3 = raw.get_data(picks=["EOG1", "EOG2", "EOG3"])
    info = mne.create_info(["VEOG", "HEOG"], raw.info["sfreq"], "eog")
    bip = mne.io.RawArray(np.vstack([e2 - e1, e3 - (e1 + e2) / 2]), info, verbose=False)
    out = raw.copy().drop_channels(["EOG1", "EOG2", "EOG3"])
    return out.add_channels([bip], force_update_info=True)


def _record(subject: int, session: str, runs: list[tuple[str, mne.io.BaseRaw]],
            keep_boundaries: bool, eog_derivation: str = "native") -> RawRecord:
    parts, rows = [], []
    for run_name, raw in runs:
        raw = raw.copy().pick(["eeg", "eog"])
        if eog_derivation == "bipolar":
            raw = bipolar_eog(raw)
        ann = raw.annotations
        cues = ann[np.isin(ann.description, CUE_CLASSES)]
        raw.set_annotations(cues)
        rows += [{"run": run_name, "artifact": False}] * len(cues)
        parts.append(raw)
    raw = parts[0] if len(parts) == 1 else mne.io.concatenate_raws(parts)
    keep = list(CUE_CLASSES) + (["BAD boundary", "EDGE boundary"] if keep_boundaries else [])
    raw.set_annotations(raw.annotations[np.isin(raw.annotations.description, keep)])
    trials = pd.DataFrame(rows, columns=["run", "trial", "artifact"])
    trials["trial"] = range(len(trials))
    c = Counter(d for d in raw.annotations.description if d in CUE_CLASSES)
    logger.info("[dreyer2023] S%02d %s: %d runs, %.0f s, %d eeg + %d eog, %.0f Hz, trials %s",
                subject, session, len(parts), raw.times[-1], raw.get_channel_types().count("eeg"),
                raw.get_channel_types().count("eog"), raw.info["sfreq"], dict(sorted(c.items())))
    return RawRecord(dataset="dreyer2023", subject=subject, session=session, raw=raw,
                     trials=trials, source="real", origin=f"moabb Dreyer2023 subject {subject}")


def load_dreyer2023(cfg: DatasetConfig) -> list[RawRecord]:
    from moabb.datasets import Dreyer2023

    set_data_source(effective_source("real"))
    ds = Dreyer2023()
    subjects = cfg.subjects if cfg.subjects is not None else tuple(range(1, N_SUBJECTS + 1))
    records = []
    for subject in subjects:
        runs = ds._get_single_subject_data(int(subject))["0"]   # {"<i><task>": Raw}, in run order
        groups: dict[str, list] = {}
        for name, raw in runs.items():
            groups.setdefault(_session_of(name), []).append((name, raw))
        for session in ("acquisition", "online"):
            if session in groups:
                records.append(_record(int(subject), session, groups[session], cfg.keep_boundaries,
                                       cfg.eog_derivation))
    return records
