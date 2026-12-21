"""BCI Competition IV 2a / 2b adapters: MOABB downloads the files, a thin .mat reader adds what MOABB drops."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

from src.datasets.contract import DatasetConfig, RawRecord
from src.logging_ui import effective_source, set_data_source

_A2_EEG = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
           "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
_EOG = ["EOG1", "EOG2", "EOG3"]
_CLASSES = {1: "left_hand", 2: "right_hand", 3: "feet", 4: "tongue"}
logger = logging.getLogger(__name__)


def _describe(name: str, trials: pd.DataFrame, raw: mne.io.BaseRaw, extra: str = "") -> None:
    c = Counter(raw.annotations.description)
    n_art = int(trials.artifact.sum())
    logger.info("[bnci] %s: %.0f s, %d ch (%d eeg + %d eog), %.0f Hz, trials %d %s, artifacts %d (%.1f%%)%s",
                name, raw.times[-1], len(raw.ch_names), raw.get_channel_types().count("eeg"),
                raw.get_channel_types().count("eog"), raw.info["sfreq"], len(trials),
                dict(sorted(c.items())), n_art, 100 * n_art / max(len(trials), 1), extra)


def bnci_paths(dataset: str, subject: int) -> list[str]:
    """[T path, E path] of one subject through MOABB (BNCI2014_001 / BNCI2014_004 ``data_path``)."""
    from moabb.datasets import BNCI2014_001, BNCI2014_004

    dataset_obj = BNCI2014_001() if dataset == "bci_iv_2a" else BNCI2014_004()
    return list(dataset_obj.data_path(subject))


def _field(record, name):
    return np.atleast_1d(np.asarray(getattr(record, name)))


def read_bnci_mat(path: str) -> list[dict]:
    """One dict per run of a BNCI .mat file: X (n, ch) in uV, trial (1-based trial-start samples),
    y (1-based classes), artifacts (0/1 per trial), fs."""
    data = sio.loadmat(path, struct_as_record=False, squeeze_me=True)["data"]
    runs = []
    for record in np.atleast_1d(data):
        runs.append({
            "X": _field(record, "X"),
            "trial": _field(record, "trial").ravel(),
            "y": _field(record, "y").ravel(),
            "artifacts": _field(record, "artifacts").ravel(),
            "fs": _field(record, "fs").ravel(),
        })
    return runs


def _raw_and_trials(run: dict, ch_names: list[str], ch_types: list[str],
                    cue_offset: float, duration: float) -> tuple[mne.io.BaseRaw, list[int], list[int]]:
    fs = float(np.ravel(run["fs"])[0])
    data = np.asarray(run["X"], dtype=float).T * 1e-6
    info = mne.create_info(ch_names, fs, ch_types)
    raw = mne.io.RawArray(data, info, verbose=False)

    trials = np.asarray(run["trial"], dtype=int).ravel()
    y = np.asarray(run["y"], dtype=int).ravel()
    artifacts = np.asarray(run["artifacts"], dtype=int).ravel()
    if len(trials):
        onsets = (trials - 1) / fs + cue_offset
        descriptions = [_CLASSES[int(label)] for label in y]
        raw.set_annotations(mne.Annotations(onsets, [duration] * len(onsets), descriptions))
    return raw, list(y), list(artifacts)


def _calibration(raws: list[mne.io.BaseRaw]) -> mne.io.BaseRaw | None:
    if not raws:
        return None
    return raws[0] if len(raws) == 1 else mne.io.concatenate_raws(raws)


def _load_2a_session(path: str, keep_boundaries: bool = False,
                     ) -> tuple[mne.io.BaseRaw, pd.DataFrame, mne.io.BaseRaw | None]:
    ch_names = _A2_EEG + _EOG
    ch_types = ["eeg"] * len(_A2_EEG) + ["eog"] * len(_EOG)
    cal_parts, trial_parts, rows = [], [], []
    for run in read_bnci_mat(path):
        raw, _, artifacts = _raw_and_trials(run, ch_names, ch_types, 2.0, 4.0)
        if len(run["trial"]) == 0:
            cal_parts.append(raw)
            continue
        run_index = len(trial_parts)
        trial_parts.append(raw)
        rows.extend({"run": str(run_index), "artifact": bool(flag)} for flag in artifacts)
    raw = trial_parts[0] if len(trial_parts) == 1 else mne.io.concatenate_raws(trial_parts)
    ann = raw.annotations
    keep = list(_CLASSES.values()) + (["BAD boundary", "EDGE boundary"] if keep_boundaries else [])
    raw.set_annotations(ann[np.isin(ann.description, keep)])
    df = pd.DataFrame(rows, columns=["run", "trial", "artifact"])
    df["trial"] = range(len(df))
    cal_secs = [c.times[-1] for c in cal_parts]       # before concatenation: it extends the first block in place
    cal = _calibration(cal_parts)
    cal_txt = (f", EOG calibration {len(cal_secs)} blocks "
               f"({', '.join(f'{x:.0f}s' for x in cal_secs)})" if cal_secs
               else ", NO EOG calibration block")
    _describe(Path(path).name, df, raw, f", {len(trial_parts)} trial runs{cal_txt}")
    return raw, df, cal


def _load_2b_run(run: dict) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    ch_names = ["C3", "Cz", "C4"] + _EOG
    ch_types = ["eeg"] * 3 + ["eog"] * len(_EOG)
    raw, _, artifacts = _raw_and_trials(run, ch_names, ch_types, 3.0, 4.5)
    df = pd.DataFrame({"run": ["0"] * len(artifacts), "trial": range(len(artifacts)),
                       "artifact": [bool(flag) for flag in artifacts]})
    return raw, df


def _subjects(cfg: DatasetConfig) -> tuple[int, ...]:
    return cfg.subjects if cfg.subjects is not None else tuple(range(1, 10))


def load_bci_iv_2a(cfg: DatasetConfig) -> list[RawRecord]:
    set_data_source(effective_source("real"))
    records = []
    for subject in _subjects(cfg):
        for session, path in zip(("T", "E"), bnci_paths("bci_iv_2a", subject)):
            raw, trials, calibration = _load_2a_session(path, cfg.keep_boundaries)
            records.append(RawRecord(dataset="bci_iv_2a", subject=int(subject), session=session,
                                     raw=raw, trials=trials, calibration=calibration,
                                     source="real", origin=str(path)))
    return records


def load_bci_iv_2b(cfg: DatasetConfig) -> list[RawRecord]:
    set_data_source(effective_source("real"))
    records = []
    file_sessions = (("1", "2", "3"), ("4", "5"))
    for subject in _subjects(cfg):
        paths = bnci_paths("bci_iv_2b", subject)
        for sessions, path in zip(file_sessions, paths):
            for session, run in zip(sessions, read_bnci_mat(path)):
                raw, trials = _load_2b_run(run)
                _describe(f"{Path(path).name} session {session}", trials, raw, ", no EOG calibration block")
                records.append(RawRecord(dataset="bci_iv_2b", subject=int(subject),
                                         session=session, raw=raw, trials=trials,
                                         source="real", origin=str(path)))
    return records
