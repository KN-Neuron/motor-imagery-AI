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

_CUES = {"T1": "left_hand", "T2": "right_hand"}
logger = logging.getLogger(__name__)


def _prepare_run(raw: mne.io.BaseRaw) -> int:
    """Standardize channel names, keep only cue annotations (T1/T2), return their count."""
    eegbci.standardize(raw)
    ann = raw.annotations
    keep = [i for i, d in enumerate(ann.description) if d in _CUES]
    raw.set_annotations(mne.Annotations(
        ann.onset[keep], ann.duration[keep], [_CUES[ann.description[i]] for i in keep]))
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
            n = _prepare_run(raw)
            parts.append(raw)
            rows.extend({"run": run, "artifact": False} for _ in range(n))
        if not parts:
            continue
        raw = parts[0] if len(parts) == 1 else mne.io.concatenate_raws(parts)
        ann = raw.annotations
        raw.set_annotations(ann[np.isin(ann.description, list(_CUES.values()))])
        df = pd.DataFrame(rows, columns=["run", "trial", "artifact"])
        df["trial"] = range(len(df))
        raws[sid] = raw
        trials[sid] = df
        n_l = int((raw.annotations.description == "left_hand").sum())
        logger.info("[physionet] S%s: %d/%d runs, %d ch, %.0f Hz, %.0f s, cues %d (L %d / R %d)", sid,
                    len(parts), len(runs), len(raw.ch_names), raw.info["sfreq"], raw.times[-1], len(df),
                    n_l, len(df) - n_l)

    kept, _ = filter_subjects(raws, cfg.physionet_exclude, cfg.sfreq, log=logger.info)
    return [RawRecord(dataset="physionet", subject=int(sid), session="0",
                      raw=raw, trials=trials[sid], source="real",
                      origin=", ".join(sorted(files[sid]))) for sid, raw in kept.items()]
