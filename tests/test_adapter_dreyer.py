"""Dreyer2023 adapter on synthetic runs in the MOABB layout (no network, no download)."""
import mne
import numpy as np
import pytest

from src.datasets import DatasetConfig, load_dataset
from src.datasets.dreyer import load_dreyer2023
from src.eval.eog_control import eog_features
from src.eval.sessions import SESSION_SPLITS

FS = 512
EEG = ["Fz", "FCz", "Cz", "CPz", "Pz", "C1", "C3", "C5", "C2", "C4", "C6", "F4", "FC2", "FC4",
       "FC6", "CP2", "CP4", "CP6", "P4", "F3", "FC1", "FC3", "FC5", "CP1", "CP3", "CP5", "P3"]


def _run(seed, n_trials=4):
    names = EEG + ["EOG1", "EOG2", "EOG3", "EMGg", "EMGd"]
    types = ["eeg"] * len(EEG) + ["eog"] * 3 + ["emg"] * 2
    raw = mne.io.RawArray(np.random.RandomState(seed).randn(len(names), FS * 12 * n_trials) * 1e-5,
                          mne.create_info(names, FS, types), verbose=False)
    onsets, desc = [], []
    for k in range(n_trials):    # each trial: 768 trial start, cue 3 s later, 781 feedback
        t0 = 1 + 12 * k
        onsets += [t0, t0 + 3, t0 + 4.25]
        desc += ["768", "left_hand" if k % 2 == 0 else "right_hand", "781"]
    raw.set_annotations(mne.Annotations(onsets, [0] * len(onsets), desc))
    return raw


class _FakeDreyer:
    def _get_single_subject_data(self, subject):
        names = ["R1acquisition", "R2acquisition", "R3online", "R4online", "R5online", "R6online"]
        return {"0": {f"{i}{n}": _run(subject * 10 + i) for i, n in enumerate(names)}}


@pytest.fixture(autouse=True)
def fake_moabb(monkeypatch):
    import moabb.datasets
    monkeypatch.setattr(moabb.datasets, "Dreyer2023", _FakeDreyer)


def test_records_split_calibration_and_online_runs():
    recs = load_dreyer2023(DatasetConfig(subjects=(3,), keep_boundaries=True))
    assert [(r.subject, r.session) for r in recs] == [(3, "acquisition"), (3, "online")]
    acq, onl = recs
    assert len(acq.trials) == 8 and len(onl.trials) == 16
    assert set(acq.raw.get_channel_types()) == {"eeg", "eog"}            # EMG dropped
    cues = [d for d in onl.raw.annotations.description if d in ("left_hand", "right_hand")]
    assert len(cues) == len(onl.trials) and onl.trials.run.nunique() == 4
    assert SESSION_SPLITS["dreyer2023"] == (("acquisition",), ("online",))


def test_cue_is_the_arrow_not_the_trial_start():
    rec = load_dreyer2023(DatasetConfig(subjects=(3,)))[0]
    ann = rec.raw.annotations
    assert list(ann.description[:2]) == ["left_hand", "right_hand"]
    assert np.allclose(ann.onset[:2], [4, 16])                        # 768 at 1 s + 3 s


def test_pipeline_and_eog_features():
    d = load_dataset("dreyer2023", DatasetConfig(subjects=(3,), eog="regression_eog",
                                                 keep_boundaries=True))
    assert d.X.shape[1:] == (3, 560) and np.bincount(d.y).tolist() == [12, 12]
    assert set(d.meta.session) == {"acquisition", "online"}
    rec = load_dreyer2023(DatasetConfig(subjects=(3,)))[0]
    f, y = eog_features(rec, 0.0, 1.25, (0.5, 30.0))
    assert f.shape == (8, 6) and y.tolist() == [0, 1] * 4


def test_bipolar_eog_cancels_the_shared_reference():
    from src.datasets.dreyer import bipolar_eog
    raw = _run(0)
    shared = np.random.RandomState(9).randn(raw.n_times) * 1e-4      # the earlobe reference
    idx = [raw.ch_names.index(c) for c in ("EOG1", "EOG2", "EOG3")]
    raw._data[idx] += shared
    e1, e2, e3 = raw.get_data(picks=["EOG1", "EOG2", "EOG3"]) - shared
    bip = bipolar_eog(raw.copy().pick(["eeg", "eog"]))
    eog = [c for c, t in zip(bip.ch_names, bip.get_channel_types()) if t == "eog"]
    assert eog == ["VEOG", "HEOG"]
    assert np.allclose(bip.get_data(picks="VEOG")[0], e2 - e1)
    assert np.allclose(bip.get_data(picks="HEOG")[0], e3 - (e1 + e2) / 2)
    recs = load_dreyer2023(DatasetConfig(subjects=(3,), eog_derivation="bipolar"))
    assert "VEOG" in recs[0].raw.ch_names and "EOG1" not in recs[0].raw.ch_names


def test_bipolar_eog_only_where_the_adapter_supports_it():
    with pytest.raises(ValueError, match="not available"):
        load_dataset("bci_iv_2a", DatasetConfig(eog_derivation="bipolar"))


def test_regression_fit_highpass_ignores_drift():
    from src.datasets.eog import remove_eog
    rng = np.random.RandomState(0)
    n, fs = FS * 60, FS
    t = np.arange(n) / fs
    eog = rng.randn(n) * 5e-5
    drift = 2e-3 * t / t[-1]                                      # slow drift in EEG only
    eeg = 0.1 * eog + rng.randn(n) * 1e-6 + drift
    info = mne.create_info(["C3", "EOG1"], fs, ["eeg", "eog"])
    raw = mne.io.RawArray(np.vstack([eeg, eog]), info, verbose=False)
    out, rep = remove_eog(raw, "regression_eog", fit_highpass=0.5)
    resid = out.copy().filter(1, None, verbose=False).get_data(picks="C3")[0]
    assert resid.std() < 3e-6 and "0.5 Hz" in rep.note
