"""TOST, minimal detectable effect and pooled decision effects (scripts/equivalence_tests.py)."""

import numpy as np
import pandas as pd
import pytest

from scripts.equivalence_tests import equivalence_table, paired_diffs, pooled_effects
from src.eval.stats import mde_paired, n_subjects_paired, paired_power, tost_paired


def test_tost_equivalent_when_differences_are_tiny():
    rng = np.random.default_rng(0)
    a = rng.normal(0.7, 0.05, 40)
    t = tost_paired(a + rng.normal(0, 0.002, 40), a, margin=0.02)
    assert t["p"] < 0.001 and t["bound"] < 0.02
    assert t["ci"][0] < t["mean_diff"] < t["ci"][1]


def test_tost_not_equivalent_for_a_real_shift_or_noisy_data():
    rng = np.random.default_rng(1)
    a = rng.normal(0.7, 0.05, 40)
    assert tost_paired(a + 0.05, a, margin=0.02)["p"] > 0.5          # shift beyond the margin
    assert tost_paired(a + rng.normal(0, 0.1, 40), a, 0.02)["p"] > 0.05   # too noisy to tell


def test_tost_bound_matches_90_percent_interval():
    d = np.array([0.01, -0.02, 0.03, 0.0, 0.015, -0.005, 0.02, 0.01, -0.01])
    t = tost_paired(d, np.zeros_like(d), margin=0.1)
    assert t["bound"] == pytest.approx(max(abs(t["ci"][0]), abs(t["ci"][1])))
    # equivalence at exactly the bound is the boundary of the alpha = 0.05 decision
    assert tost_paired(d, np.zeros_like(d), margin=t["bound"])["p"] == pytest.approx(0.05, abs=1e-6)


def test_mde_is_consistent_with_power_and_sample_size():
    sd, n = 0.05, 9
    mde = mde_paired(sd, n)
    assert paired_power(mde, sd, n) == pytest.approx(0.8, abs=1e-6)
    assert n_subjects_paired(sd, mde) in (n, n + 1)
    assert mde_paired(sd, n, alternative="greater") < mde          # one-sided needs less
    assert mde_paired(sd, 100) < mde                                 # more subjects, smaller MDE
    assert np.isnan(mde_paired(0.0, n))


def _write_compare(root, name, cond, ref, acc_ref, shift, model="eegnet", proto="session"):
    d = root / name
    d.mkdir()
    subj = [f"ds:{i}" for i in range(len(acc_ref))]
    rows = [dict(run=r.split(":")[0], protocol=proto, pipeline=model, condition=r, dataset="ds",
                 subject_uid=s, acc=a, n_classes=2)
            for r, accs in ((ref, acc_ref), (cond, acc_ref + shift)) for s, a in zip(subj, accs)]
    pd.DataFrame(rows).to_csv(d / "conditions.csv", index=False)
    pd.DataFrame([dict(dataset="ds", n_classes=2, condition=cond, versus=ref)]).to_csv(
        d / "paired.csv", index=False)


def test_pooled_effect_averages_cells_within_subject(tmp_path):
    rng = np.random.default_rng(2)
    base = rng.uniform(0.6, 0.8, 12)
    _write_compare(tmp_path, "compare_session_eegnet", "reg:eegnet", "none:eegnet", base, 0.02)
    _write_compare(tmp_path, "compare_session_ts_lr", "reg:ts_lr", "none:ts_lr", base, 0.04,
                   "ts_lr")
    # not a preprocessing decision: ignored
    _write_compare(tmp_path, "compare_x_eegnet", "bin:eegnet", "full:eegnet", base, 0.3)
    diffs = paired_diffs(tmp_path)
    assert set(diffs.model) == {"eegnet", "ts_lr"} and len(diffs) == 24
    pe = pooled_effects(diffs, margin=0.02)
    assert len(pe) == 1 and pe.n_cells.iloc[0] == 2 and pe.n_subjects.iloc[0] == 12
    assert pe.estimate.iloc[0] == pytest.approx(0.03)
    eq = equivalence_table(diffs, margin=0.02)
    assert len(eq) == 2 and not eq.equivalent.any()
