"""PhysioNet EEGMMIDB adapter: keeps the old loader (src/data/loading.py, subjects.py)."""

from __future__ import annotations

import contextlib
import io
import logging
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.datasets import eegbci

from src.data.loader import find_edf_files
from src.data.loading import download_dataset, load_raw_subjects
from src.data.subjects import filter_subjects
from src.datasets.contract import DatasetConfig, RawRecord
from src.logging_ui import effective_source, set_data_source

# T1 / T2 mean different things by run (PhysioNet EEGMMIDB page; run table in mne.datasets.eegbci):
# runs 3, 4, 7, 8, 11, 12 (left vs right hand, executed / imagined): T1 left fist, T2 right fist;
# runs 5, 6, 9, 10, 13, 14 (hands vs feet): T1 both fists, T2 both feet. T0 (rest) is dropped.
_CUES = {"T1": "left_hand", "T2": "right_hand"}
_CUES_HANDS_FEET = {"T1": "both_fists", "T2": "feet"}
BOUNDARIES = ("BAD boundary", "EDGE boundary")   # added by mne.io.concatenate_raws at run joins
_HANDS_FEET_RUNS = {"R05", "R06", "R09", "R10", "R13", "R14"}
CUE_CLASSES = tuple(_CUES.values()) + tuple(_CUES_HANDS_FEET.values())
logger = logging.getLogger(__name__)


def cues_for_run(run: str) -> dict[str, str]:
    """Annotation -> class name for one run (e.g. 'R06')."""
    return _CUES_HANDS_FEET if run.upper() in _HANDS_FEET_RUNS else _CUES


def _prepare_run(raw: mne.io.BaseRaw, run: str = "R04") -> int:
    """Standardize channel names, keep cue annotations (T1/T2) named by the run, return count."""
    eegbci.standardize(raw)
    cues = cues_for_run(run)
    ann = raw.annotations
    keep = [i for i, d in enumerate(ann.description) if d in cues]
    raw.set_annotations(mne.Annotations(
        ann.onset[keep], ann.duration[keep], [cues[ann.description[i]] for i in keep]))
    return len(keep)


def load_physionet(cfg: DatasetConfig) -> list[RawRecord]:
    set_data_source(effective_source("real"))
    runs = list(cfg.physionet_runs)
    files = (find_edf_files(cfg.data_dir, runs) if cfg.data_dir
             else download_dataset(desired_runs=runs, exclude=set()))
    if cfg.subjects is not None:
        wanted = {int(s) for s in cfg.subjects}
        files = {sid: p for sid, p in files.items() if int(sid) in wanted}

    logger.info("[physionet] %d subjects found in %s, runs %s", len(files), cfg.data_dir or "kagglehub", runs)
    raws, trials = {}, {}
    for sid in sorted(files, key=int):
        by_run = {Path(f).stem[4:].upper(): f for f in files[sid]}
        parts, rows = [], []
        for run in runs:
            if run not in by_run:
                continue
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  # old loader prints and draws tqdm; we log instead
                loaded = load_raw_subjects({sid: [by_run[run]]}, sfreq=cfg.sfreq)
            if sid not in loaded:
                logger.warning("[physionet] S%s %s skipped: sfreq != %s Hz", sid, run, cfg.sfreq)
                continue
            raw = loaded[sid]
            n = _prepare_run(raw, run)
            parts.append(raw)
            rows.extend({"run": run, "artifact": False} for _ in range(n))
        if not parts:
            continue
        raw = parts[0] if len(parts) == 1 else mne.io.concatenate_raws(parts)
        ann = raw.annotations
        keep = list(CUE_CLASSES) + (list(BOUNDARIES) if cfg.keep_boundaries else [])
        raw.set_annotations(ann[np.isin(ann.description, keep)])
        df = pd.DataFrame(rows, columns=["run", "trial", "artifact"])
        df["trial"] = range(len(df))
        raws[sid] = raw
        trials[sid] = df
        cue = np.isin(raw.annotations.description, list(CUE_CLASSES))
        counts = pd.Series(raw.annotations.description[cue]).value_counts()
        logger.info("[physionet] S%s: %d/%d runs, %d ch, %.0f Hz, %.0f s, cues %d (%s)", sid,
                    len(parts), len(runs), len(raw.ch_names), raw.info["sfreq"], raw.times[-1], len(df),
                    " / ".join(f"{c} {n}" for c, n in counts.items()))

    kept, _ = filter_subjects(raws, cfg.physionet_exclude, cfg.sfreq, log=logger.info)
    return [RawRecord(dataset="physionet", subject=int(sid), session="0",
                      raw=raw, trials=trials[sid], source="real",
                      origin=", ".join(sorted(files[sid]))) for sid, raw in kept.items()]
