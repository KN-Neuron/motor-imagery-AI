"""PhysioNet adapter on synthetic EDFs (no network). Files: <dir>/S001/S001R04.edf like the real layout."""
import mne
import numpy as np
import pytest

from src.datasets import DatasetConfig, load_dataset
from src.datasets.physionet import load_physionet
from src.datasets.pipeline import _filter  # the band-pass of load_dataset


def _edf(path, sfreq, n_trials=3, names=("C3..", "C4..", "Fp1.", "Fc3.")):
    rng = np.random.RandomState(1)
    raw = mne.io.RawArray(rng.randn(len(names), int(sfreq * 40)) * 1e-5, mne.create_info(list(names), sfreq, "eeg"), verbose=False)
    onsets = [2.0 + 10 * i for i in range(n_trials)]
    raw.set_annotations(mne.Annotations(onsets, [4.0] * n_trials, ["T0", "T1", "T2"][:n_trials]))
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose=False)


@pytest.fixture
def tree(tmp_path):
    for sid, sf in (("001", 160.0), ("002", 160.0), ("088", 128.0), ("089", 160.0)):
        for run in ("R04", "R08", "R12"):
            _edf(tmp_path / f"S{sid}" / f"S{sid}{run}.edf", sf)
    return tmp_path


def test_records_channels_annotations_and_trials(tree):
    recs = load_physionet(DatasetConfig(data_dir=str(tree), physionet_exclude="koellod2023"))
    assert [r.subject for r in recs] == [1, 2]          # 088 (128 Hz) and 089 (excluded) dropped
    r = recs[0]
    assert r.dataset == "physionet" and r.session == "0" and r.calibration is None
    assert r.raw.ch_names == ["C3", "C4", "Fp1", "FC3"]  # canonical 10-10 names
    assert set(r.raw.get_channel_types()) == {"eeg"} and r.raw.info["sfreq"] == 160.0
    assert set(r.raw.annotations.description) == {"left_hand", "right_hand"}   # T0 (rest) not a cue
    assert len(r.trials) == len(r.raw.annotations) == 6      # 3 runs x (T1, T2)
    assert list(r.trials.columns) == ["run", "trial", "artifact"] and not r.trials.artifact.any()
    assert list(r.trials.run) == ["R04", "R04", "R08", "R08", "R12", "R12"]


def test_cue_onsets_equal_annotation_onsets_in_concatenated_signal(tree):
    r = load_physionet(DatasetConfig(data_dir=str(tree), physionet_exclude="none", subjects=(1,)))[0]
    on = r.raw.annotations.onset[:2]
    assert abs(on[0] - 12.0) < 1e-3 and abs(on[1] - 22.0) < 1e-3   # T1 at 12 s, T2 at 22 s in the first run


def test_subjects_filter_and_exclude_none_keeps_all_valid_sfreq(tree):
    recs = load_physionet(DatasetConfig(data_dir=str(tree), physionet_exclude="none"))
    assert [r.subject for r in recs] == [1, 2, 89]
    assert [r.subject for r in load_physionet(DatasetConfig(data_dir=str(tree), physionet_exclude="none", subjects=(2,)))] == [2]


def test_keep_boundaries_marks_run_joins_and_keeps_every_trial(tree):
    cfg = dict(data_dir=str(tree), physionet_exclude="none", subjects=(1,))
    old = load_physionet(DatasetConfig(**cfg))[0]
    new = load_physionet(DatasetConfig(**cfg, keep_boundaries=True))[0]
    desc = list(new.raw.annotations.description)
    assert desc.count("EDGE boundary") == 2 and desc.count("BAD boundary") == 2   # 3 runs, 2 joins
    assert "EDGE boundary" not in old.raw.annotations.description               # old behaviour kept
    kw = dict(cfg, montage="all", eog="none", band=(7.0, 30.0))
    a = load_dataset("physionet", kw)
    b = load_dataset("physionet", dict(kw, keep_boundaries=True))
    assert len(a.y) == len(b.y) and (a.y == b.y).all()          # no trial lost at the joins
    f_old, f_new = old.raw.copy(), new.raw.copy()
    _filter(f_old, DatasetConfig()), _filter(f_new, DatasetConfig())
    j = old.raw.n_times // 3                                    # first join (equal-length runs)
    near, far = slice(j - 20, j), slice(j // 2 - 20, j // 2)
    assert not np.allclose(f_old.get_data()[:, near], f_new.get_data()[:, near])
    assert np.allclose(f_old.get_data()[:, far], f_new.get_data()[:, far])
