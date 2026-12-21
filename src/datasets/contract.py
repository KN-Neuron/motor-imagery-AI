"""
Contract of the unified dataset layer. Signatures and result types only; every function is
implemented by the tasks of the ``unify-datasets`` plan.

Order of steps (identical for every dataset):
Raw -> reference -> remove_eog -> channel selection / bipolar derivations -> band-pass
-> resample (anti-aliased, events rescaled) -> epochs relative to CUE -> per-(subject_uid, session)
label-free normalization. Nothing after ``load_dataset`` branches on the dataset name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mne
import numpy as np
import pandas as pd

DATASETS = ("physionet", "bci_iv_2a", "bci_iv_2b", "dreyer2023")
MONTAGES = ("common22", "bipolar3", "all")  # "all": every EEG channel of one dataset (not 2b, not pooled)
EOG_METHODS = ("regression_eog", "regression_proxy", "highpass", "ica_eog", "none")
EOG_FIT_SOURCES = ("calibration", "session")
EOG_DERIVATIONS = ("native", "bipolar")
BIPOLAR_EOG_DATASETS = ("dreyer2023",)    # adapters that implement eog_derivation="bipolar"
REFERENCES = ("native", "car")
CLASS_NAMES = ("left_hand", "right_hand")  # default classes, y = 0, 1 (binary)
# every cue class an adapter may annotate; ``DatasetConfig.classes`` picks a subset, y = its index
# (2a: + feet, tongue; PhysioNet hands/feet runs: both_fists, feet)
ALL_CLASSES = ("left_hand", "right_hand", "feet", "tongue", "both_fists")
META_COLUMNS = ("dataset", "subject", "subject_uid", "session", "run", "trial", "artifact_flag")
PROXY_CHANNELS = ("Fp1", "Fp2", "AF7", "AF8", "F7", "F8")


@dataclass(frozen=True)
class DatasetConfig:
    montage: str = "bipolar3"
    reference: str = "native"
    eog: str = "highpass"
    eog_fit: str = "session"             # regression_eog only; falls back to session with a log line
    eog_highpass: float = 1.0            # `highpass` method cutoff, identical for all datasets
    # regression_eog: high-pass (Hz) the data the coefficients are FITTED on (applied to the
    # unfiltered raw); None fits on the raw as recorded (earlier behaviour). Recordings without
    # hardware filters (Dreyer2023) carry DC offsets and drifts that otherwise set the coefficients.
    eog_fit_highpass: float | None = None
    # "native": EOG channels as recorded; "bipolar": derivations that cancel the shared reference
    # (adapters that know their electrode layout; so far Dreyer2023: VEOG, HEOG)
    eog_derivation: str = "native"
    band: tuple[float, float] = (7.0, 30.0)
    causal: bool = False
    sfreq: float = 160.0
    tmin: float = 0.5                    # seconds after cue
    tmax: float = 4.0                    # exclusive: n_times = round((tmax - tmin) * sfreq)
    normalization: str = "zscore_subject_channel"  # per (subject_uid, session), label-free
    # statistics from all trials of the session ("all", transductive) or only from its first
    # ``norm_calib_trials`` kept trials in time order ("first_n", a label-free calibration)
    norm_fit: str = "all"
    norm_calib_trials: int = 20
    reject_artifacts: bool = False
    subjects: tuple[int, ...] | None = None
    data_dir: str | None = None          # PhysioNet EDF directory; BNCI uses MNE_DATA
    physionet_exclude: str = "koellod2023"
    physionet_runs: tuple[str, ...] = ("R04", "R08", "R12")
    classes: tuple[str, ...] = CLASS_NAMES  # y = index in this tuple; other classes dropped
    # keep MNE's BAD/EDGE boundary annotations where adapters join runs (PhysioNet, 2a), so the
    # band-pass filters each run separately (skip_by_annotation='edge') and no epoch spans a join;
    # False reproduces the earlier behaviour (filter across joins)
    keep_boundaries: bool = False


@dataclass
class RawRecord:
    """One (subject, session) as an adapter returns it: continuous data, cue annotations."""

    dataset: str
    subject: int
    session: str
    raw: mne.io.BaseRaw                  # types eeg/eog only, volts, annotations onset == cue
                                         # (+ BAD/EDGE boundary at run joins if keep_boundaries)
    trials: pd.DataFrame                 # one row per cue annotation, same order: run, trial, artifact
    calibration: mne.io.BaseRaw | None = None  # EOG calibration block (2a only), same channels as raw
    source: str = "UNSPECIFIED"          # "real" (adapters reading recordings) | "synthetic" (test fixtures)
    origin: str = ""                      # file path(s) or generator description, for the log


@dataclass
class EogReport:
    method: str
    fit_source: str | None = None        # "calibration" | "session" | "proxy" | None
    fell_back: bool = False              # calibration requested but unavailable
    n_fit_samples: int = 0
    dropped: tuple[str, ...] = ()
    note: str = ""
    # regression_eog: largest |coefficient| over EEG channels and EOG regressors. Above
    # COEF_PLAUSIBLE an EEG channel would carry more of the eye signal than the electrode at the
    # eye, so the regression is fitting something other than ocular propagation.
    coef_abs_max: float | None = None
    n_ica_excluded: int | None = None    # ica_eog: number of ocular components removed


@dataclass
class UnifiedData:
    X: np.ndarray                        # float32 (n_trials, n_channels, n_times), volts
    y: np.ndarray                        # index in info["class_names"] (default 0 left, 1 right)
    meta: pd.DataFrame                   # columns META_COLUMNS
    info: dict = field(default_factory=dict)  # channels, sfreq, window, filter, eog, reference, rejected, ...


Adapter = Callable[[DatasetConfig], list[RawRecord]]


def register_adapter(name: str, adapter: Adapter) -> None:
    """Register ``adapter(cfg) -> list[RawRecord]`` under ``name`` (tests register synthetic ones)."""
    from src.datasets.adapters import register_adapter as _register
    _register(name, adapter)


def remove_eog(raw: mne.io.BaseRaw, method: str, *, calibration: mne.io.BaseRaw | None = None,
               fit: str = "session", highpass: float = 1.0,
               fit_highpass: float | None = None) -> tuple[mne.io.BaseRaw, EogReport]:
    """
    Continuous-signal EOG removal, label-free, BEFORE epoching and normalization. Returns a copy
    without any channel of type eog (and without proxy channels for ``regression_proxy``).
    The reference must already be set. Coefficients are fitted per call (= per subject and session).
    Implemented in ``src/datasets/eog.py``.
    """
    from src.datasets.eog import remove_eog as _impl
    return _impl(raw, method, calibration=calibration, fit=fit, highpass=highpass,
                 fit_highpass=fit_highpass)


def load_dataset(name: str, cfg: DatasetConfig | dict | None = None) -> UnifiedData:
    """Implemented in ``src/datasets/pipeline.py``."""
    from src.datasets.pipeline import load_dataset as _impl
    return _impl(name, cfg)
