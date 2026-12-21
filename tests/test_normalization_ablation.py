"""Normalization / alignment ablation: statistics from a label-free calibration (first N trials)."""

import numpy as np
import pytest

from src.data.normalization import ea_reference, normalize_subject
from src.datasets import DatasetConfig, load_dataset, register_adapter
from tests.synthetic_datasets import adapter_for


def _X(seed=0, n=40, c=3, t=50):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, c, t) * np.array([1.0, 3.0, 0.5])[None, :, None] + 2.0
    X[n // 2 :] *= 4.0  # drift: later trials are louder
    return X.astype(np.float64)


def test_zscore_from_first_trials_uses_only_them():
    X = _X()
    out = normalize_subject(X, "zscore_subject_channel", fit=slice(0, 10))
    head = out[:10]
    assert np.allclose(head.mean(axis=(0, 2)), 0, atol=1e-5)
    assert np.allclose(head.std(axis=(0, 2)), 1, atol=1e-4)
    assert out[20:].std() > 2.0  # the louder later trials are not rescaled to 1
    full = normalize_subject(X, "zscore_subject_channel")
    assert np.allclose(full.std(axis=(0, 2)), 1, atol=1e-4)
    assert np.allclose(
        normalize_subject(X, "zscore_subject_channel", fit=np.arange(40)), full, atol=1e-5
    )


def test_euclidean_alignment_from_first_trials_whitens_them():
    X = _X(1)
    out = normalize_subject(X, "euclidean_alignment", fit=slice(0, 10)).astype(np.float64)
    head = out[:10]
    cov = np.einsum("nct,ndt->cd", head, head) / (head.shape[0] * head.shape[2])
    assert np.allclose(cov, np.eye(3), atol=1e-6)
    full = normalize_subject(X, "euclidean_alignment").astype(np.float64)
    cov_full = np.einsum("nct,ndt->cd", full, full) / (full.shape[0] * full.shape[2])
    assert np.allclose(cov_full, np.eye(3), atol=1e-6)
    assert np.allclose(
        ea_reference(X[:10]) @ ea_reference(X[:10]),
        np.linalg.inv(np.einsum("nct,ndt->cd", X[:10], X[:10]) / (10 * 50)),
        rtol=1e-6,
        atol=1e-9,
    )
    with pytest.raises(ValueError):
        normalize_subject(X, "euclidean_alignment", fit=slice(0, 0))
    assert normalize_subject(X, "none", fit=slice(0, 5)) is X


def test_loader_norm_fit_first_n_and_validation():
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1,), n_trials=40))
    kw = dict(montage="bipolar3", eog="none")
    allfit = load_dataset("bci_iv_2b", DatasetConfig(**kw))
    calib = load_dataset("bci_iv_2b", DatasetConfig(**kw, norm_fit="first_n", norm_calib_trials=10))
    assert calib.info["norm_fit"] == "first 10 trials" and allfit.info["norm_fit"] == "all"
    head = calib.X[:10].astype(np.float64)
    assert np.allclose(head.mean(axis=(0, 2)), 0, atol=1e-4)
    assert np.allclose(head.std(axis=(0, 2)), 1, atol=1e-3)
    assert not np.allclose(calib.X, allfit.X)
    ea = load_dataset(
        "bci_iv_2b",
        DatasetConfig(
            **kw, normalization="euclidean_alignment", norm_fit="first_n", norm_calib_trials=10
        ),
    )
    h = ea.X[:10].astype(np.float64)
    assert np.allclose(np.einsum("nct,ndt->cd", h, h) / (10 * h.shape[2]), np.eye(3), atol=1e-3)
    for bad in (dict(norm_fit="last"), dict(norm_fit="first_n", norm_calib_trials=1)):
        with pytest.raises(ValueError):
            load_dataset("bci_iv_2b", DatasetConfig(**kw, **bad))
