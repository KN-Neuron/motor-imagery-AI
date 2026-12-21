"""Same output type for all three datasets; nothing downstream branches on the dataset name."""
import numpy as np
import pytest

from src.datasets import DatasetConfig, load_dataset, register_adapter
from src.datasets.contract import META_COLUMNS
from tests.synthetic_datasets import adapter_for, make_record

NAMES = ("physionet", "bci_iv_2a", "bci_iv_2b")


@pytest.fixture(autouse=True)
def _adapters():
    for n in NAMES:
        register_adapter(n, adapter_for(n))


@pytest.mark.parametrize("eog", ["none", "highpass"])
def test_identical_type_shape_channels_bipolar3(eog):
    out = {n: load_dataset(n, DatasetConfig(montage="bipolar3", eog=eog)) for n in NAMES}
    ref = out["bci_iv_2b"]
    for d in out.values():
        assert d.X.dtype == np.float32 and d.X.shape[1:] == (3, 560)
        assert d.info["channels"] == ref.info["channels"] and d.info["sfreq"] == 160.0
        assert set(np.unique(d.y)) <= {0, 1}
        assert list(d.meta.columns) == list(META_COLUMNS)
        assert len(d.meta) == len(d.X) == len(d.y)


def test_each_eog_method_gives_the_same_output_shape():
    for n, method in (("physionet", "regression_proxy"), ("bci_iv_2a", "regression_eog"),
                      ("bci_iv_2b", "regression_eog")):
        d = load_dataset(n, DatasetConfig(montage="bipolar3", eog=method))
        assert d.X.shape[1:] == (3, 560) and d.info["eog"]["method"] == method


def test_2b_native_channels_match_derived_bipolar_names_and_order():
    a = load_dataset("bci_iv_2b", DatasetConfig(montage="bipolar3", eog="none"))
    b = load_dataset("physionet", DatasetConfig(montage="bipolar3", eog="none"))
    assert a.info["channels"] == b.info["channels"]  # same list, same order (C3, Cz, C4 role)
    assert "approximation" in b.info["montage_note"].lower()


def test_common22_only_for_physionet_and_2a():
    a, p = (load_dataset(n, DatasetConfig(montage="common22", eog="none")) for n in ("bci_iv_2a", "physionet"))
    assert a.X.shape[1] == p.X.shape[1] == 22 and a.info["channels"] == p.info["channels"]
    with pytest.raises(ValueError):
        load_dataset("bci_iv_2b", DatasetConfig(montage="common22"))


def test_missing_channel_is_an_error_not_zero_fill():
    def adapter(cfg):
        rec = make_record("physionet", 1)
        rec.raw.drop_channels(["CP3"])
        return [rec]
    register_adapter("physionet", adapter)
    with pytest.raises(KeyError):
        load_dataset("physionet", DatasetConfig(montage="bipolar3"))


def test_only_left_right_and_meta_uid_unique_per_dataset():
    d = load_dataset("bci_iv_2a", DatasetConfig(montage="common22", eog="none"))
    assert len(d.y) == 2 * 2 * 2          # 2 subjects x 4 L/R (feet and tongue dropped)
    assert set(d.meta.subject_uid) == {"bci_iv_2a:01", "bci_iv_2a:02"}
    assert d.info["rejected"]["other_class"] > 0


def test_artifact_flag_kept_by_default_and_rejectable_identically():
    keep = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    drop = load_dataset("bci_iv_2b", DatasetConfig(eog="none", reject_artifacts=True))
    assert keep.meta.artifact_flag.sum() == 2 and len(drop.y) == len(keep.y) - 2
    assert drop.info["rejected"]["artifact"] == 2


def test_no_eog_channel_ever_reaches_X():
    for n in ("bci_iv_2a", "bci_iv_2b"):
        for eog in ("none", "highpass", "regression_eog"):
            d = load_dataset(n, DatasetConfig(eog=eog))
            assert not any(c.startswith("EOG") for c in d.info["channels"])


def test_normalization_does_not_leak_between_subjects():
    base = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1, 3)))  # subject 2 replaced
    other = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    m1, o1 = base.meta.subject == 1, other.meta.subject == 1
    np.testing.assert_allclose(base.X[m1.values], other.X[o1.values], rtol=1e-6, atol=0)
