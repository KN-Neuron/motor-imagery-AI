"""TODO 5.5: trial ids in the session and EOG-only outputs, and the EEG-beyond-EOG test.
Synthetic data."""

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.datasets import register_adapter
from src.eval.eog_control import eog_features
from tests.synthetic_datasets import adapter_for, make_record


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eog_features_trial_ids_follow_the_cue_rows():
    rec = make_record("bci_iv_2a", 1, n_trials=8)   # classes cycle left, right, feet, tongue
    f, y, t = eog_features(rec, return_trials=True)
    assert t.tolist() == [0, 1, 4, 5] and y.tolist() == [0, 1, 0, 1] and len(f) == 4
    assert len(eog_features(rec)) == 2                 # default return unchanged


def _paired(n_sub=6, n=80, eeg_extra=True, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for s in range(n_sub):
        y = rng.randint(0, 2, n)
        eye = rng.randn(n) + 0.8 * (2 * y - 1)            # EOG evidence
        brain = rng.randn(n) + 1.5 * (2 * y - 1)          # independent EEG evidence
        lin = 0.5 * eye + (brain if eeg_extra else 0.0)
        rows.append(pd.DataFrame({
            "subject_uid": f"bci_iv_2b:{s + 1:02d}", "y": y,
            "p_eog": 1 / (1 + np.exp(-eye)), "p_eeg": 1 / (1 + np.exp(-lin))}))
    return pd.concat(rows, ignore_index=True)


def test_residual_test_detects_eeg_beyond_eog():
    m = _script("eog_residual_test")
    per = m.residual_test(_paired(eeg_extra=True))
    assert (per.p_eeg_given_eog < 1e-3).all() and (per.coef_eeg > 0).all()
    g = m.group_summary(per).set_index("dataset")
    assert g.loc["all", "p_eeg_given_eog"] < 1e-10 and g.loc["all", "n_sig_holm_eeg_given_eog"] == 6


def test_residual_test_null_when_eeg_only_repeats_eog():
    m = _script("eog_residual_test")
    per = m.residual_test(_paired(eeg_extra=False))   # EEG output is a monotone copy of EOG
    assert (per.lr_eeg_given_eog < 1e-3).all()
    g = m.group_summary(per).set_index("dataset")
    assert g.loc["all", "p_eeg_given_eog"] > 0.99 and g.loc["all", "n_sig_holm_eeg_given_eog"] == 0
    # calibration under the null: EEG = EOG + pure noise, p roughly uniform over many subjects
    rng = np.random.RandomState(1)
    d = _paired(n_sub=200, n=60, eeg_extra=False, seed=2)
    d["p_eeg"] = 1 / (1 + np.exp(-rng.randn(len(d))))
    p = m.residual_test(d).p_eeg_given_eog
    assert 0.02 < (p < 0.05).mean() < 0.1


def test_pairing_checks_columns_and_labels():
    m = _script("eog_residual_test")
    base = pd.DataFrame({"pipeline": "a", "subject_uid": "x:01", "session": "4", "trial": [0, 1, 2],
                         "y": [0, 1, 0], "p_last": [0.2, 0.7, 0.4]})
    with pytest.raises(SystemExit, match="lacks"):
        m.pair_trials(base.drop(columns="trial"), base, "a")
    with pytest.raises(SystemExit, match="labels differ"):
        m.pair_trials(base, base.assign(y=[1, 1, 0]), "a")
    # seeds are averaged, unmatched trials dropped
    eeg = pd.concat([base.assign(seed=0), base.assign(seed=1, p_last=[0.4, 0.9, 0.6])])
    out = m.pair_trials(eeg, base.iloc[:2], "a")
    assert len(out) == 2 and np.allclose(out.p_eeg, [0.3, 0.8])


def test_session_and_eog_runs_pair_trial_by_trial(tmp_path):
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1, 2, 3),
                                              sessions=("1", "4"), n_trials=24))
    eeg, eog = tmp_path / "eeg", tmp_path / "eog"
    args = ["--config", "configs/unified/bipolar3_no_eog.yaml", "--mode", "session",
            "--datasets", "bci_iv_2b", "--pipelines", "csp_lda_k2", "--seeds", "0", "1",
            "--resume", "--cache-dir", str(tmp_path / "c"), "--out", str(eeg)]
    _script("run_unified").main(args)
    _script("run_eog_control").main(["--datasets", "bci_iv_2b", "--out", str(eog)])
    te = pd.read_csv(eeg / "per_trial.csv")
    to = pd.read_csv(eog / "per_trial.csv")
    assert {"session", "trial"} <= set(te.columns) & set(to.columns)
    assert (te.session.astype(str) == "4").all() and (to.session.astype(str) == "4").all()
    # each (subject, trial) appears once per seed; labels agree with the EOG run on shared trials
    assert te.groupby(["subject_uid", "trial"]).size().eq(2).all()
    first = pd.read_csv(eeg / "per_trial.csv")
    _script("run_unified").main(args)                   # resumed: cached parts, same ids
    assert pd.read_csv(eeg / "per_trial.csv")[["trial", "y"]].equals(first[["trial", "y"]])
    summary = _script("eog_residual_test").main(
        ["--eeg-run", str(eeg), "--eog-run", str(eog), "--out", str(tmp_path / "r")])
    assert set(summary.dataset) == {"bci_iv_2b", "all"} and (summary.n_subjects == 3).all()
    assert (tmp_path / "r" / "report.md").exists()
