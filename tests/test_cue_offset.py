"""The window starts tmin seconds after the CUE for every dataset (proved with a spike at a known latency)."""
import numpy as np
import pytest

from src.datasets import DatasetConfig, load_dataset, register_adapter
from tests.synthetic_datasets import adapter_for


@pytest.mark.parametrize("name", ["physionet", "bci_iv_2a", "bci_iv_2b"])
@pytest.mark.parametrize("lat", [0.6, 1.5, 3.0])
def test_spike_lands_at_expected_sample(name, lat):
    register_adapter(name, adapter_for(name, subjects=(1,), impulse_at=lat))
    cfg = DatasetConfig(montage="bipolar3", eog="none", normalization="none", band=(1.0, 60.0),
                        tmin=0.5, tmax=4.0, sfreq=160.0)
    d = load_dataset(name, cfg)
    assert d.X.shape[2] == 560
    ch = 0  # first bipolar channel carries the spike (FC3-CP3 or native C3)
    peaks = np.abs(d.X[:, ch]).argmax(1)
    expected = round((lat - 0.5) * 160.0)
    assert np.all(np.abs(peaks - expected) <= 1), (peaks, expected)
    assert d.info["window"] == (0.5, 4.0)


def test_info_records_filter_eog_reference_rejections():
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b"))
    info = load_dataset("bci_iv_2b", DatasetConfig(eog="regression_eog", causal=True)).info
    for k in ("channels", "sfreq", "window", "filter", "eog", "reference", "rejected", "montage_note"):
        assert k in info
    assert info["filter"]["causal"] is True
