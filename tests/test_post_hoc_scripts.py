"""Post hoc analyses: trial pairs of scripts/class_alternation.py, the Stieger2021 epoching of
src/datasets/stieger.py on a fake container, the reuse of finished parts in
scripts/split_sensitivity.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import class_alternation as ca  # noqa: E402
import split_sensitivity as ss  # noqa: E402


def _meta(rows):
    return pd.DataFrame(rows, columns=["subject_uid", "session", "run", "trial"])


def test_previous_only_consecutive_trials_of_one_run():
    meta = _meta([("a", 0, "R04", 0), ("a", 0, "R04", 1), ("a", 0, "R04", 3),   # gap 1 -> 3
                  ("a", 0, "R08", 4),                                           # new run
                  ("b", 0, "R08", 5),                                           # new subject
                  ("b", 0, "R08", 6)])
    y = np.array([0, 1, 1, 0, 1, 0])
    assert ca.previous(meta, y).tolist() == [-1, 0, -1, -1, -1, 1]


def _data(y, meta):
    return SimpleNamespace(y=np.asarray(y), meta=meta)


def test_split_trials_and_balanced_accuracy():
    meta = _meta([("a", 0, "R04", t) for t in range(5)])
    y = [0, 1, 0, 0, 1]                    # transitions: alt, alt, repeat, alt
    data = _data(y, meta)
    prev = ca.previous(meta, np.array(y))
    # a model that only inverts the previous class: right on alternations, wrong on repeats
    pred = np.where(prev >= 0, 1 - prev, 0)
    trials = pd.DataFrame(dict(subject_uid="a", seed=0, y=y, pred=pred))
    trials["correct"] = (trials.y == trials.pred).astype(int)
    t = ca.split_trials(trials, data, "subject_uid")
    assert t.transition.tolist() == ["alternation", "alternation", "repeat", "alternation"]
    per = ca.per_subject_split(t, "subject_uid")
    r = per.iloc[0]
    assert (r["alternation"], r["repeat"], r["balanced"]) == (1.0, 0.0, 0.5)
    assert r["raw"] == pytest.approx(0.75)          # 3 of 4 pairs alternate: inflated by 25 pp


def test_split_trials_refuses_misaligned_rows():
    meta = _meta([("a", 0, "R04", t) for t in range(3)])
    trials = pd.DataFrame(dict(subject_uid="a", seed=0, y=[1, 0, 0], pred=0, correct=0))
    with pytest.raises(ValueError, match="do not match"):
        ca.split_trials(trials, _data([0, 1, 0], meta), "subject_uid")


class _Trial(SimpleNamespace):
    pass


def _fake_container(srate=100):
    labels = ["C3", "C4", "FZ", "FP1", "XX"]     # XX is not a 10-05 name: dropped
    trials = [_Trial(tasknumber=1, artifact=0, targetnumber=2),     # left_right, left
              _Trial(tasknumber=1, artifact=1, targetnumber=1),     # artefact: dropped
              _Trial(tasknumber=1, artifact=0, targetnumber=1),     # left_right, right
              _Trial(tasknumber=2, artifact=0, targetnumber=4),     # up_down, down
              _Trial(tasknumber=2, artifact=0, targetnumber=3),     # up_down, up
              _Trial(tasknumber=3, artifact=0, targetnumber=1)]     # 2D block: not used
    n = 4 * srate                                  # -2 s .. +2 s
    time = [np.arange(n) - 2 * srate for _ in trials]
    data = []
    for k in range(len(trials)):
        x = np.zeros((len(labels), n))
        x[:, :2 * srate] = 10.0 + k               # target period, offset in microvolts
        x[:, 2 * srate:] = 1000.0                 # cursor period: must not enter the epoch
        data.append(x)
    return SimpleNamespace(SRATE=srate, chaninfo=SimpleNamespace(
        label=np.array(labels), noisechan=np.array([])), TrialData=trials, time=time, data=data)


def test_stieger_epochs_cue_period_only(monkeypatch):
    import moabb.datasets

    from src.datasets import stieger

    c = _fake_container()

    class Fake:
        def __init__(self, sessions):
            pass

        def data_path(self, subject):
            return ["fake.mat"]

        @staticmethod
        def _load_container(f):
            return c

    monkeypatch.setattr(moabb.datasets, "Stieger2021", Fake)
    out = stieger.subject_epochs(1, sfreq=100.0)
    X, y, ch = out["left_right"]
    assert ch == ["C3", "C4", "Fz", "Fp1"]
    assert y.tolist() == [0, 1] and out["up_down"][1].tolist() == [1, 0]
    assert X.shape == (2, 4, 200)                   # -2 .. 0 s at 100 Hz
    # constant target-period signal minus its baseline = 0; the cursor period (1000 uV) is absent
    assert np.abs(X).max() < 1e-12


def test_split_sensitivity_reuses_finished_parts(tmp_path):
    calls = []

    def fn():
        calls.append(1)
        return pd.DataFrame(dict(subject_uid=["a"], acc=[0.6]))

    a = ss.cached_part(tmp_path, "x_split0", fn)
    b = ss.cached_part(tmp_path, "x_split0", fn)
    assert len(calls) == 1 and a.equals(b)


def test_split_seed_changes_fold_assignment():
    from src.eval.nlnso import nlnso_splits

    subj = np.repeat(np.arange(20), 3)
    tests = {s: [tuple(te) for _, _, _, te in nlnso_splits(subj, 5, seed=s)] for s in (0, 1)}
    assert tests[0] != tests[1]
    for s in (0, 1):     # every subject tested exactly once whatever the split seed
        assert sorted(np.concatenate(tests[s]).tolist()) == list(range(20))
