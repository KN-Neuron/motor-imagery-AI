"""run_unified / pool_datasets / unified configs on synthetic data."""
import glob

import numpy as np
import pytest
import yaml

from src.datasets import DatasetConfig, register_adapter
from src.datasets.pipeline import pool_datasets
from src.eval.unified import run_unified
from tests.synthetic_datasets import adapter_for

NAMES = ["physionet", "bci_iv_2a", "bci_iv_2b"]


@pytest.fixture
def pooled():
    for n in NAMES:
        register_adapter(n, adapter_for(n, subjects=(1, 2, 3, 4), n_trials=12))
    return pool_datasets(NAMES, DatasetConfig(montage="bipolar3", eog="highpass"))


class _Probe:
    seen: list = []

    def __init__(self, seed): pass

    def fit(self, X, y, Xv, yv):
        _Probe.seen.append((len(X), len(Xv)))
        self.m = X.mean(0).mean(-1)
        return self

    def predict_proba(self, X):
        p = np.full((len(X), 2), 0.5)
        return p


def test_pooled_and_cross_modes_run_with_subject_uid(pooled):
    assert set(pooled.meta.dataset) == set(NAMES) and pooled.X.shape[1:] == (3, 560)
    per, trials = run_unified(pooled, "pooled", _Probe, "probe", n_outer=3)
    assert set(per.subject) == set(pooled.meta.subject_uid)       # every subject_uid tested exactly once
    per, _ = run_unified(pooled, "cross", _Probe, "probe", train_dataset="physionet", test_dataset="bci_iv_2b")
    assert all(u.startswith("bci_iv_2b") for u in per.subject)


def test_fit_never_sees_test_rows(pooled):
    seen = {}

    class P(_Probe):
        def fit(self, X, y, Xv, yv):
            seen["rows"] = len(X) + len(Xv)
            return super().fit(X, y, Xv, yv)

    run_unified(pooled, "cross", P, "p", train_dataset="physionet", test_dataset="bci_iv_2a")
    n_phys = int((pooled.meta.dataset == "physionet").sum())
    assert seen["rows"] == n_phys


@pytest.mark.parametrize("path", sorted(glob.glob("configs/unified/*.yaml")))
def test_unified_configs_are_valid(path):
    cfg = yaml.safe_load(open(path))["dataset"]
    from src.datasets.pipeline import _config, _validate
    _validate("bci_iv_2a", _config(cfg))
