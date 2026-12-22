"""
``load_dataset``: the single path from an adapter's ``RawRecord`` list to ``UnifiedData``.

Steps (identical for every dataset, no branching on the dataset name except through the
adapter and the montage/EOG modules that validate what is meaningful):
reference -> remove_eog -> montage -> band-pass -> resample -> epochs at CUE -> normalization.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import Counter

import mne
import numpy as np
import pandas as pd

from src.data.normalization import NORMALIZATIONS, normalize_subject
from src.datasets.adapters import get_adapter
from src.datasets.contract import (
    ALL_CLASSES,
    BIPOLAR_EOG_DATASETS,
    DATASETS,
    EOG_DERIVATIONS,
    EOG_FIT_SOURCES,
    EOG_METHODS,
    META_COLUMNS,
    MONTAGES,
    REFERENCES,
    DatasetConfig,
    RawRecord,
    UnifiedData,
    remove_eog,
)
from src.datasets.eog import COEF_PLAUSIBLE
from src.datasets.montage import apply_reference, select_montage
from src.logging_ui import data_badge, effective_source, set_data_source

log = logging.getLogger(__name__)

# cue annotation -> event code; classes not in ``cfg.classes`` are filtered out explicitly below
_EVENT_ID = {name: i + 1 for i, name in enumerate(ALL_CLASSES)}


def _config(cfg) -> DatasetConfig:
    if cfg is None:
        return DatasetConfig()
    if isinstance(cfg, DatasetConfig):
        return cfg
    fields = {f.name for f in dataclasses.fields(DatasetConfig)}
    unknown = set(cfg) - fields
    if unknown:
        raise ValueError(f"unknown dataset config keys: {sorted(unknown)}")
    return DatasetConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()})


def _validate(name: str, cfg: DatasetConfig) -> None:
    for value, allowed, what in ((name, DATASETS, "dataset"), (cfg.montage, MONTAGES, "montage"),
                                 (cfg.eog, EOG_METHODS, "eog"), (cfg.eog_fit, EOG_FIT_SOURCES, "eog_fit"),
                                 (cfg.reference, REFERENCES, "reference"),
                                 (cfg.normalization, NORMALIZATIONS, "normalization")):
        if value not in allowed:
            raise ValueError(f"unknown {what} '{value}', choose from {tuple(allowed)}")
    if cfg.normalization == "exp_moving_standardization":
        raise ValueError("exp_moving_standardization is a continuous-signal method, not supported here")
    if cfg.eog_derivation not in EOG_DERIVATIONS:
        raise ValueError(f"unknown eog_derivation {cfg.eog_derivation!r}, choose from {EOG_DERIVATIONS}")
    if cfg.eog_derivation != "native" and name not in BIPOLAR_EOG_DATASETS:
        raise ValueError(f"eog_derivation {cfg.eog_derivation!r} is not available for {name!r}")
    if cfg.norm_fit not in ("all", "first_n"):
        raise ValueError(f"norm_fit must be 'all' or 'first_n', got {cfg.norm_fit!r}")
    if cfg.norm_fit == "first_n" and cfg.norm_calib_trials < 2:
        raise ValueError(f"norm_calib_trials must be >= 2, got {cfg.norm_calib_trials}")
    # tmin < 0 (before the cue) only for time-resolved analyses; up to 2 s, inside every
    # dataset's inter-trial interval
    if not cfg.tmax > cfg.tmin >= -2.0:
        raise ValueError(f"need -2 <= tmin < tmax, got ({cfg.tmin}, {cfg.tmax})")
    unknown = set(cfg.classes) - set(ALL_CLASSES)
    if unknown or len(cfg.classes) < 2 or len(set(cfg.classes)) != len(cfg.classes):
        raise ValueError(f"classes must be >= 2 distinct names from {ALL_CLASSES}, got {cfg.classes}")


def class_counts(y: np.ndarray, classes) -> str:
    """'left_hand 10 / right_hand 9' for the log."""
    return " / ".join(f"{c} {int((y == i).sum())}" for i, c in enumerate(classes))


def _filter(raw: mne.io.BaseRaw, cfg: DatasetConfig) -> None:
    kw = dict(phase="minimum") if cfg.causal else {}   # MNE: minimum phase == causal
    raw.filter(cfg.band[0], cfg.band[1], fir_design="firwin", skip_by_annotation="edge", verbose=False, **kw)


def _process(rec: RawRecord, name: str, cfg: DatasetConfig, rejected: Counter, eog_reports: list):
    n_cues, local = len(rec.trials), Counter()
    raw = rec.raw.copy()
    cal = rec.calibration.copy() if rec.calibration is not None else None
    raw = apply_reference(raw, cfg.reference, cfg.montage, name)
    if cal is not None:
        cal = apply_reference(cal, cfg.reference, cfg.montage, name)
    raw, report = remove_eog(raw, cfg.eog, calibration=cal, fit=cfg.eog_fit, highpass=cfg.eog_highpass,
                             fit_highpass=cfg.eog_fit_highpass)
    eog_reports.append(report)
    if "eog" in raw.get_channel_types():
        raise RuntimeError("remove_eog left an EOG channel in the data")
    raw, note = select_montage(raw, cfg.montage, name)
    _filter(raw, cfg)
    if float(raw.info["sfreq"]) != float(cfg.sfreq):
        raw.resample(cfg.sfreq, verbose=False)   # anti-aliased; annotations are in seconds, so cues follow

    events, _ = mne.events_from_annotations(raw, event_id=_EVENT_ID, verbose=False)
    if len(events) != len(rec.trials):
        raise ValueError(f"{name} subject {rec.subject}: {len(events)} cue annotations but "
                         f"{len(rec.trials)} rows in trials")
    codes = [_EVENT_ID[c] for c in cfg.classes]
    wanted = np.isin(events[:, 2], codes)
    local["other_class"] = int((~wanted).sum())
    idx = np.flatnonzero(wanted)
    present = {c: _EVENT_ID[c] for c in cfg.classes if _EVENT_ID[c] in set(events[idx, 2])}
    epochs = mne.Epochs(raw, events[idx], present, tmin=cfg.tmin,
                        tmax=cfg.tmax - 1.0 / cfg.sfreq, baseline=None, preload=True, verbose=False)
    keep = idx[epochs.selection]
    local["boundary"] = len(idx) - len(keep)
    X = epochs.get_data().astype(np.float32)
    code_to_y = {code: i for i, code in enumerate(codes)}
    y = np.array([code_to_y[c] for c in events[keep, 2]], dtype=np.int64)
    trials = rec.trials.iloc[keep].reset_index(drop=True)
    flag = trials["artifact"].to_numpy(dtype=bool)
    if cfg.reject_artifacts:
        local["artifact"] = int(flag.sum())
        X, y, trials, flag = X[~flag], y[~flag], trials[~flag].reset_index(drop=True), flag[~flag]
    # per (subject, session), no labels; "first_n": statistics only from the earliest trials
    fit = slice(0, cfg.norm_calib_trials) if cfg.norm_fit == "first_n" else None
    X = normalize_subject(X, cfg.normalization, fit=fit).astype(np.float32)
    rejected.update(local)
    log.info("[%s] S%02d session %-2s | cues %3d -> kept %3d (%s), dropped %s | EOG %s%s | %d ch",
             name, rec.subject, rec.session, n_cues, len(y), class_counts(y, cfg.classes),
             dict(local), report.method,
             f" fit={report.fit_source}" + (" (FALLBACK: no calibration block)" if report.fell_back else "")
             if report.fit_source else "", len(raw.ch_names))
    meta = pd.DataFrame({
        "dataset": name, "subject": rec.subject, "subject_uid": f"{name}:{rec.subject:02d}",
        "session": rec.session, "run": trials["run"].astype(str), "trial": trials["trial"].astype(int),
        "artifact_flag": flag})
    return X, y, meta[list(META_COLUMNS)], list(raw.ch_names), note


def load_dataset(name: str, cfg: DatasetConfig | dict | None = None) -> UnifiedData:
    cfg = _config(cfg)
    _validate(name, cfg)
    t0 = time.time()
    records = get_adapter(name)(cfg)
    sources = {effective_source(r.source) for r in records}
    if len(sources) > 1:
        raise ValueError(f"{name}: records mix data sources {sorted(sources)}; refusing to continue")
    source = sources.pop() if sources else "unknown"
    set_data_source(source)
    origins = sorted({r.origin for r in records if r.origin})
    badge = data_badge(source)
    log.info("%s [%s] loading | montage=%s reference=%s eog=%s band=%s Hz causal=%s window=%.1f-%.1f s @ %.0f Hz "
             "norm=%s reject_artifacts=%s", badge, name, cfg.montage, cfg.reference, cfg.eog, tuple(cfg.band),
             cfg.causal, cfg.tmin, cfg.tmax, cfg.sfreq, cfg.normalization, cfg.reject_artifacts)
    log.info("%s [%s] adapter returned %d records (%d subjects) in %.0f s; preprocessing...", badge, name,
             len(records), len({r.subject for r in records}), time.time() - t0)
    if origins:
        log.info("%s [%s] origin: %s%s", badge, name, origins[0], f" (+{len(origins) - 1} more)" if len(origins) > 1 else "")
    if cfg.subjects is not None:
        records = [r for r in records if r.subject in set(cfg.subjects)]
    if not records:
        raise ValueError(f"{name}: no records (check data location and subject selection)")
    rejected, reports = Counter(other_class=0, boundary=0, artifact=0), []
    parts, channels, note = [], None, ""
    for rec in records:
        X, y, meta, chs, note = _process(rec, name, cfg, rejected, reports)
        if channels is not None and chs != channels:
            raise ValueError(f"{name}: channel lists differ between records: {chs} vs {channels}")
        channels = chs
        parts.append((X, y, meta))
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    meta = pd.concat([p[2] for p in parts], ignore_index=True)
    missing = [c for i, c in enumerate(cfg.classes) if not (y == i).any()]
    if missing:   # e.g. feet requested from BCI IV 2b, which has only left / right hand
        raise ValueError(f"{name}: no trials of classes {missing}; this dataset cannot be "
                         f"evaluated with classes {list(cfg.classes)}")
    info = {
        "dataset": name, "channels": channels, "sfreq": float(cfg.sfreq), "window": (cfg.tmin, cfg.tmax),
        "n_times": int(X.shape[2]), "class_names": list(cfg.classes), "montage": cfg.montage,
        "montage_note": note, "reference": cfg.reference, "normalization": cfg.normalization,
        "norm_fit": cfg.norm_fit if cfg.norm_fit == "all" else f"first {cfg.norm_calib_trials} trials",
        "filter": {"band": tuple(cfg.band), "causal": cfg.causal,
                   "phase": "minimum" if cfg.causal else "zero"},
        "eog": {"method": cfg.eog, "fit": cfg.eog_fit, "highpass": cfg.eog_highpass,
                "fit_highpass": cfg.eog_fit_highpass, "derivation": cfg.eog_derivation,
                "fit_sources": dict(Counter(r.fit_source for r in reports)),
                "n_fallbacks": sum(r.fell_back for r in reports),
                # regression quality per (subject, session) record: largest |coefficient|
                "coef_abs_max": [r.coef_abs_max for r in reports if r.coef_abs_max is not None],
                "n_coef_implausible": sum((r.coef_abs_max or 0) > COEF_PLAUSIBLE for r in reports),
                "n_ica_excluded": [r.n_ica_excluded for r in reports
                                   if r.n_ica_excluded is not None],
                "note": next((r.note for r in reports if r.note), "")},
        "rejected": dict(rejected), "reject_artifacts": cfg.reject_artifacts, "n_trials": len(y),
        "data_source": source, "origins": origins[:20],
    }
    per_subj = meta.groupby("subject_uid").size()
    log.info("%s [%s] DONE in %.0f s: X %s float32, %d subjects, trials/subject min %d / median %d / max %d, "
             "%s, rejected %s, channels %s", badge, name, time.time() - t0, X.shape, len(per_subj),
             per_subj.min(), int(per_subj.median()), per_subj.max(), class_counts(y, cfg.classes),
             dict(rejected), channels)
    return UnifiedData(X=X, y=y, meta=meta, info=info)


def pool_datasets(names: list[str], cfg: DatasetConfig | dict | None = None) -> UnifiedData:
    """Concatenate several datasets that share channels, sfreq and n_times (e.g. ``bipolar3``)."""
    parts = [load_dataset(n, cfg) for n in names]
    ref = parts[0].info
    for p in parts[1:]:
        if p.info["channels"] != ref["channels"] or p.X.shape[1:] != parts[0].X.shape[1:]:
            raise ValueError(f"{p.info['dataset']} does not share channels/shape with {ref['dataset']}; "
                             "use a montage common to all (bipolar3) or fewer datasets")
    info = dict(ref, dataset="+".join(names), n_trials=sum(len(p.y) for p in parts),
                per_dataset={p.info["dataset"]: p.info for p in parts})
    return UnifiedData(X=np.concatenate([p.X for p in parts]), y=np.concatenate([p.y for p in parts]),
                       meta=pd.concat([p.meta for p in parts], ignore_index=True), info=info)
