"""New PhysioNet path vs the old build_epochs on synthetic EDFs. The old path stays under its old key;
the new one differs on purpose by one sample (tmax exclusive, 640 vs 641) - everything else must match."""
import mne
import numpy as np

from src.datasets import DatasetConfig, load_dataset
from src.eval.data import build_epochs, load_raw


def _edf(path, seed):
    rng = np.random.RandomState(seed)
    raw = mne.io.RawArray(rng.randn(2, 160 * 60) * 1e-5, mne.create_info(["C3..", "C4.."], 160.0, "eeg"), verbose=False)
    raw.set_annotations(mne.Annotations([2.0, 12.0, 22.0, 32.0], 4.0, ["T1", "T2", "T1", "T2"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose=False)


def test_new_physionet_path_matches_old_numerically(tmp_path):
    for sid, seed in (("001", 0), ("002", 1)):
        for run in ("R04", "R08", "R12"):
            _edf(tmp_path / f"S{sid}" / f"S{sid}{run}.edf", seed)
    old_raw = load_raw({"data_dir": str(tmp_path), "exclude": "none", "sfreq": 160.0})
    Xo, yo, so, chs, _ = build_epochs(old_raw, (7.0, 30.0), 0.0, 4.0, normalization="none")
    d = load_dataset("physionet", DatasetConfig(
        data_dir=str(tmp_path), physionet_exclude="none", montage="all", eog="none", reference="native",
        band=(7.0, 30.0), tmin=0.0, tmax=4.0, normalization="none", sfreq=160.0))
    np.testing.assert_array_equal(d.y, yo)
    np.testing.assert_array_equal(d.meta.subject.to_numpy(), so)
    np.testing.assert_allclose(d.X, Xo[..., : d.X.shape[2]], rtol=1e-5, atol=1e-12)
