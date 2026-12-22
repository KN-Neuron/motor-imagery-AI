"""Null control: ShuffledLabels / --shuffle-train-labels and scripts/null_control_report.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.pipelines import ShuffledLabels, SklearnPipeline, shuffled_registry

REPO = Path(__file__).resolve().parents[1]


class _Spy:
    classes_ = np.array([0, 1])

    def fit(self, X_tr, y_tr, X_val, y_val):
        self.y_tr, self.y_val = np.asarray(y_tr), np.asarray(y_val)
        return self

    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))


def test_labels_are_permuted_in_fit_only_and_reproducibly():
    y_tr = np.r_[np.zeros(50), np.ones(50)].astype(int)
    y_val = np.r_[np.zeros(10), np.ones(10)].astype(int)
    a, b = ShuffledLabels(_Spy(), seed=3), ShuffledLabels(_Spy(), seed=3)
    a.fit(np.zeros((100, 2)), y_tr, np.zeros((20, 2)), y_val)
    b.fit(np.zeros((100, 2)), y_tr, np.zeros((20, 2)), y_val)
    # same labels, new order
    assert sorted(a.y_tr) == sorted(y_tr) and not np.array_equal(a.y_tr, y_tr)
    assert np.array_equal(a.y_tr, b.y_tr) and np.array_equal(a.y_val, b.y_val)  # resume-safe
    assert list(a.classes_) == [0, 1] and a.predict_proba(np.zeros((4, 2))).shape == (4, 2)
    assert getattr(a, "uses_val", True) is True


def test_shuffled_model_is_at_chance_on_separable_data():
    rng = np.random.RandomState(0)
    n, c, t = 400, 3, 128
    y = rng.randint(0, 2, n)
    X = rng.randn(n, c, t)
    X[:, 0] *= np.where(y == 1, 3.0, 1.0)[:, None]   # class = variance of channel 0 (CSP-friendly)
    tr, te = np.arange(300), np.arange(300, 400)
    reg = {"csp": lambda seed: SklearnPipeline("csp_lda", seed, n_components=2)}
    real = reg["csp"](0).fit(X[tr], y[tr], X[:0], y[:0])
    null = shuffled_registry(reg)["csp"](0).fit(X[tr], y[tr], X[:0], y[:0])
    acc = lambda m: np.mean(m.predict_proba(X[te]).argmax(1) == y[te])   # noqa: E731
    assert acc(real) > 0.9
    assert 0.35 < acc(null) < 0.65


def _trials(rng, acc_of_seed, n_subj=20, n=100, p1=0.5):
    """Test trials of 5 seeds: y ~ Bernoulli(p1) per subject,
    correct ~ Bernoulli(acc_of_seed(seed, y))."""
    rows = []
    for subj in range(n_subj):
        y = (rng.rand(n) < p1).astype(int)
        for seed in range(5):
            acc = acc_of_seed(seed, y)
            rows.append(pd.DataFrame(dict(
                pipeline="eegnet|physionet", subject=subj, fold=0, seed=seed, y=y,
                correct=(rng.rand(n) < acc).astype(int), dataset="physionet")))
    return pd.concat(rows)


def test_null_control_report_flags_leaks(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "ncr", REPO / "scripts" / "null_control_report.py")
    ncr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ncr)
    rng = np.random.RandomState(1)
    cases = {
        "null_ok": lambda s, y: 0.5,
        "null_leaky": lambda s, y: 0.8,
        # always predicts class 1 in 60/40 test sets: 60% accuracy, no leak
        "null_majority": lambda s, y: (y == 1).astype(float),
        # one permutation kept part of the labels: only seed 0 is above chance
        "null_one_seed": lambda s, y: 0.62 if s == 0 else 0.5,
    }
    for name, f in cases.items():
        d = tmp_path / name
        d.mkdir()
        p1 = 0.6 if name == "null_majority" else 0.5
        _trials(rng, f, p1=p1).to_csv(d / "per_trial.csv", index=False)
    assert ncr.main(["--root", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    df = pd.read_csv(tmp_path / "out" / "null_control.csv").set_index("run")
    assert df.loc["null_leaky", "leak"]
    assert not df.loc[["null_ok", "null_majority", "null_one_seed"], "leak"].any()
    assert df.loc["null_majority", "leak_nominal"]                   # the old criterion was fooled
    assert abs(df.loc["null_majority", "chance_majority"] - 0.6) < 0.03
    verdict = (tmp_path / "out" / "verdict.txt").read_text()
    assert "LEAK SUSPECTED in: null_leaky/" in verdict and "null_majority" in verdict

