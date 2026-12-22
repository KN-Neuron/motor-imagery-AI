import numpy as np
import pytest

from src.datasets.montage import BIPOLAR3_NAMES, COMMON22, apply_reference, select_montage
from tests.synthetic_datasets import make_record


def _eeg_only(name):
    raw = make_record(name).raw
    raw.drop_channels([c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eog"])
    return raw


def test_common22_order_and_values_for_physionet_and_2a():
    for name in ("physionet", "bci_iv_2a"):
        raw = _eeg_only(name)
        out, _ = select_montage(raw, "common22", name)
        assert out.ch_names == COMMON22
        np.testing.assert_array_equal(out.get_data(), raw.get_data(picks=COMMON22))


def test_common22_rejected_for_2b():
    with pytest.raises(ValueError):
        select_montage(_eeg_only("bci_iv_2b"), "common22", "bci_iv_2b")


def test_bipolar3_derivation_and_native_2b():
    raw = _eeg_only("bci_iv_2a")
    out, note = select_montage(raw, "bipolar3", "bci_iv_2a")
    assert out.ch_names == BIPOLAR3_NAMES and "APPROXIMATION" in note
    d = raw.get_data(picks=["FC3", "FCz", "FC4"]) - raw.get_data(picks=["CP3", "CPz", "CP4"])
    np.testing.assert_allclose(out.get_data(), d, atol=1e-12)
    b = _eeg_only("bci_iv_2b")
    out, _ = select_montage(b, "bipolar3", "bci_iv_2b")
    assert out.ch_names == BIPOLAR3_NAMES
    np.testing.assert_array_equal(out.get_data(), b.get_data(picks=["C3", "Cz", "C4"]))


def test_missing_channel_raises_keyerror():
    raw = _eeg_only("physionet")
    raw.drop_channels(["CP4"])
    with pytest.raises(KeyError):
        select_montage(raw, "bipolar3", "physionet")


def test_all_montage_keeps_every_channel_except_in_2b():
    for ds in ("physionet", "bci_iv_2a"):
        raw = _eeg_only(ds)
        out, _ = select_montage(raw, "all", ds)
        assert out.ch_names == raw.ch_names
    with pytest.raises(ValueError):
        select_montage(_eeg_only("bci_iv_2b"), "all", "bci_iv_2b")


def test_input_not_modified():
    raw = _eeg_only("physionet")
    before = raw.get_data().copy()
    select_montage(raw, "bipolar3", "physionet")
    np.testing.assert_array_equal(raw.get_data(), before)
    assert len(raw.ch_names) > 3


def test_car_zero_mean_across_eeg_and_leaves_eog():
    raw = make_record("bci_iv_2a").raw
    out = apply_reference(raw, "car", "common22", "bci_iv_2a")
    assert np.abs(out.get_data(picks="eeg").mean(0)).max() < 1e-12
    np.testing.assert_array_equal(out.get_data(picks="eog"), raw.get_data(picks="eog"))


def test_native_is_identity_and_car_rejected_where_meaningless():
    raw = make_record("bci_iv_2b").raw
    np.testing.assert_array_equal(apply_reference(raw, "native", "bipolar3", "bci_iv_2b").get_data(), raw.get_data())
    with pytest.raises(ValueError):
        apply_reference(raw, "car", "bipolar3", "bci_iv_2b")
    with pytest.raises(ValueError):
        apply_reference(make_record("physionet").raw, "car", "bipolar3", "physionet")
    with pytest.raises(ValueError):
        apply_reference(raw, "linked", "all", "physionet")
