"""BNCI adapters on tiny synthetic .mat files in the real layout (no network, no MOABB download)."""
import numpy as np
import pytest
import scipy.io as sio

import src.datasets.bnci as bnci
from src.datasets import DatasetConfig

FS = 250
A2_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]


def _run(n_ch, trials, y, art, seconds):
    return dict(X=np.random.RandomState(0).randn(int(FS * seconds), n_ch) * 10.0,   # microvolts
                trial=np.asarray(trials, dtype=np.int32), y=np.asarray(y, dtype=np.uint8), fs=FS,
                classes=np.array(["left hand", "right hand", "feet", "tongue"], dtype=object),
                artifacts=np.asarray(art, dtype=np.uint8), gender="F", age=25)


def _save(path, runs):
    arr = np.empty(len(runs), dtype=[(k, "O") for k in runs[0]])
    for i, r in enumerate(runs):
        for k, v in r.items():
            arr[i][k] = v
    sio.savemat(path, {"data": arr})


@pytest.fixture
def mats(tmp_path, monkeypatch):
    empty = dict(X=np.random.RandomState(1).randn(FS * 20, 25) * 10.0, trial=np.array([], dtype=np.int32),
                 y=np.array([], dtype=np.uint8), fs=FS, classes=np.array([], dtype=object),
                 artifacts=np.array([], dtype=np.uint8), gender="F", age=25)
    trial_starts = [251, 251 + 2000, 251 + 4000, 251 + 6000]       # 1-based sample of trial start (1.0 s + k*8 s)
    a_t = [empty, empty, empty] + [_run(25, trial_starts, [1, 2, 3, 4], [0, 1, 0, 0], 40) for _ in range(6)]
    _save(tmp_path / "A03T.mat", a_t)
    _save(tmp_path / "A03E.mat", a_t)
    b = [_run(6, [251, 2501, 5001], [1, 2, 1], [1, 0, 0], 40)]
    for n in ("B03T", "B03E"):
        _save(tmp_path / f"{n}.mat", b * (3 if n.endswith("T") else 2))
    monkeypatch.setattr(bnci, "bnci_paths", lambda ds, s: [str(tmp_path / f"{'A' if ds == 'bci_iv_2a' else 'B'}{s:02d}T.mat"),
                                                           str(tmp_path / f"{'A' if ds == 'bci_iv_2a' else 'B'}{s:02d}E.mat")])
    return tmp_path


def test_read_bnci_mat_runs(mats):
    runs = bnci.read_bnci_mat(str(mats / "A03T.mat"))
    assert len(runs) == 9 and runs[0]["X"].shape == (FS * 20, 25) and len(runs[0]["trial"]) == 0
    assert list(runs[3]["trial"]) == [251, 2251, 4251, 6251] and list(runs[3]["artifacts"]) == [0, 1, 0, 0]
    assert runs[3]["fs"] == FS


def test_2a_records_sessions_channels_units_calibration_artifacts(mats):
    recs = bnci.load_bci_iv_2a(DatasetConfig(subjects=(3,)))
    assert [(r.subject, r.session) for r in recs] == [(3, "T"), (3, "E")]
    r = recs[0]
    assert r.raw.ch_names == A2_NAMES + ["EOG1", "EOG2", "EOG3"]
    assert r.raw.get_channel_types().count("eeg") == 22 and r.raw.get_channel_types().count("eog") == 3
    assert 1e-6 < float(np.median(r.raw.get_data(picks="eeg").std(1))) < 1e-4   # volts, not microvolts
    assert r.calibration is not None and r.calibration.ch_names == r.raw.ch_names
    assert abs(r.calibration.times[-1] - 3 * 20) < 0.1                         # 3 calibration runs concatenated
    assert len(r.raw.annotations) == len(r.trials) == 6 * 4
    assert set(r.raw.annotations.description) == {"left_hand", "right_hand", "feet", "tongue"}
    assert list(r.trials.artifact[:4]) == [False, True, False, False]
    assert list(r.trials.run[:5]) == ["0", "0", "0", "0", "1"]


def test_2a_cue_is_trial_start_plus_2s(mats):
    r = bnci.load_bci_iv_2a(DatasetConfig(subjects=(3,)))[0]
    # first trial: start sample 251 (1-based) -> 1.0 s, cue at 3.0 s; the runs are concatenated afterwards
    assert abs(r.raw.annotations.onset[0] - 3.0) < 1e-6
    assert abs(r.raw.annotations.onset[1] - 11.0) < 1e-6      # +8 s


def test_2b_five_sessions_no_calibration_cue_plus_3s(mats):
    recs = bnci.load_bci_iv_2b(DatasetConfig(subjects=(3,)))
    assert [r.session for r in recs] == ["1", "2", "3", "4", "5"]
    r = recs[0]
    assert r.raw.ch_names == ["C3", "Cz", "C4", "EOG1", "EOG2", "EOG3"] and r.calibration is None
    assert abs(r.raw.annotations.onset[0] - 4.0) < 1e-6        # start 1.0 s + 3 s
    assert set(r.raw.annotations.description) == {"left_hand", "right_hand"}
    assert list(r.trials.artifact) == [True, False, False]
