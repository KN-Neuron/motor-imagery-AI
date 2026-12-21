"""Evaluation over subject_uid: within-dataset, cross-dataset, pooled. No test statistic reaches training."""
import numpy as np
import pandas as pd
import pytest

from src.eval.unified import unified_splits

UIDS = [f"{d}:{i:02d}" for d in ("physionet", "bci_iv_2a", "bci_iv_2b") for i in range(1, 7)]
META = pd.DataFrame({"subject_uid": np.repeat(UIDS, 4), "dataset": [u.split(":")[0] for u in np.repeat(UIDS, 4)]})


def _disjoint(tr, va, te):
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))


def test_within_dataset_each_dataset_separately_each_subject_tested_once():
    for ds in ("physionet", "bci_iv_2a", "bci_iv_2b"):
        tested = []
        for fold, tr, va, te in unified_splits(META, "within", dataset=ds, n_outer=3):
            _disjoint(tr, va, te)
            assert all(u.startswith(ds) for u in (*tr, *va, *te))
            tested += list(te)
        assert sorted(tested) == sorted(u for u in UIDS if u.startswith(ds))


def test_cross_dataset_trains_on_one_tests_on_other():
    (fold, tr, va, te), = list(unified_splits(META, "cross", train_dataset="physionet", test_dataset="bci_iv_2a"))
    assert all(u.startswith("physionet") for u in (*tr, *va)) and all(u.startswith("bci_iv_2a") for u in te)
    assert set(te) == {u for u in UIDS if u.startswith("bci_iv_2a")}


def test_pooled_leave_subjects_out_covers_every_uid_once():
    tested = []
    for fold, tr, va, te in unified_splits(META, "pooled", n_outer=6):
        _disjoint(tr, va, te)
        tested += list(te)
    assert sorted(tested) == sorted(UIDS)


def test_same_original_subject_number_in_two_datasets_never_shares_a_group():
    assert len(set(UIDS)) == 18   # 2a:03 and 2b:03 are different people
    for _, tr, va, te in unified_splits(META, "pooled", n_outer=6):
        assert set(tr).isdisjoint(te)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        list(unified_splits(META, "bogus"))
