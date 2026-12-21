"""Evaluation pieces for the paper: LOSO / min validation, stratified pooled folds, training caps,
within-subject cross-session protocol, EOG-only control, statistics, provenance.
Synthetic data only."""

import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.datasets import register_adapter
from src.datasets.contract import UnifiedData
from src.eval import stats
from src.eval.eog_control import run_eog_control
from src.eval.nlnso import nlnso_splits
from src.eval.provenance import code_hash, provenance
from src.eval.sessions import (
    SESSION_SPLITS,
    parse_session_split,
    run_cross_session,
    stratified_holdout,
    tail_holdout,
)
from src.eval.unified import cap_trials_per_subject, stratified_subject_splits, unified_splits
from tests.synthetic_datasets import adapter_for, make_record


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- splits ----------


def test_nlnso_defaults_unchanged_and_min_val_and_loso():
    subj = np.repeat(np.arange(9), 4)
    old = list(nlnso_splits(subj, 5, 0.15, 0))
    new = list(nlnso_splits(subj, 5, 0.15, 0, min_val=1))
    assert all(
        (a[1] == b[1]).all() and (a[2] == b[2]).all() and (a[3] == b[3]).all()
        for a, b in zip(old, new)
    )
    assert all(len(va) == 1 for _, _, va, _ in old)  # the 9-subject problem from the brief
    assert all(len(va) == 3 for _, _, va, _ in nlnso_splits(subj, 5, 0.15, 0, min_val=3))
    loso = list(nlnso_splits(subj, 0, 0.15, 0, min_val=2))
    assert len(loso) == 9 and all(len(te) == 1 for *_, te in loso)
    assert sorted(int(te[0]) for *_, te in loso) == list(range(9))
    with pytest.raises(ValueError):
        list(nlnso_splits(np.arange(3), 3, 0.15, 0, min_val=2))


def test_stratified_pooled_folds_balance_datasets():
    uids = (
        [f"physionet:{i:02d}" for i in range(20)]
        + [f"bci_iv_2a:{i:02d}" for i in range(9)]
        + [f"bci_iv_2b:{i:02d}" for i in range(9)]
    )
    groups = [u.split(":")[0] for u in uids]
    tested = []
    for _, tr, va, te in stratified_subject_splits(uids, groups, n_outer=5, seed=1, min_val=3):
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        assert set(tr) | set(va) | set(te) == set(uids)
        counts = pd.Series([u.split(":")[0] for u in te]).value_counts()
        assert counts.get("bci_iv_2a", 0) in (1, 2) and counts.get("bci_iv_2b", 0) in (1, 2)
        assert counts.get("physionet", 0) == 4
        assert {u.split(":")[0] for u in va} == {"physionet", "bci_iv_2a", "bci_iv_2b"} and len(
            va
        ) >= 3
        tested += list(te)
    assert sorted(tested) == sorted(uids)


def test_unified_splits_stratify_flag_only_changes_pooled():
    meta = pd.DataFrame(
        {
            "subject_uid": [f"{d}:{i}" for d in ("a", "b") for i in range(6)],
            "dataset": [d for d in ("a", "b") for _ in range(6)],
        }
    )
    plain = list(unified_splits(meta, "pooled", n_outer=3))
    strat = list(unified_splits(meta, "pooled", n_outer=3, stratify=True))
    assert len(plain) == len(strat) == 3
    for *_, te in strat:
        assert sum(u.startswith("a") for u in te) == 2


def test_cap_trials_per_subject_is_balanced_and_stays_inside_mask():
    uid = np.repeat(["s1", "s2", "s3"], [40, 10, 30])
    y = np.tile([0, 1], 40)
    mask = uid != "s3"
    keep = cap_trials_per_subject(uid, y, mask, 12, seed=0)
    assert not keep[uid == "s3"].any()
    assert keep[uid == "s1"].sum() == 12 and (y[keep & (uid == "s1")] == 0).sum() == 6
    assert keep[uid == "s2"].sum() == 10
    assert (cap_trials_per_subject(uid, y, mask, None) == mask).all()


# ---------- within-subject cross-session ----------


class _Recorder:
    calls: list = []

    def __init__(self, seed, uses_val=True):
        self.uses_val = uses_val

    def fit(self, X, y, Xv, yv):
        _Recorder.calls.append((set(X[:, 0, 0].astype(int)), set(Xv[:, 0, 0].astype(int))))
        return self

    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))


def _session_data():
    n = 40
    meta = pd.DataFrame(
        {
            "dataset": "bci_iv_2a",
            "subject": np.repeat([1, 2], n),
            "subject_uid": np.repeat(["bci_iv_2a:01", "bci_iv_2a:02"], n),
            "session": np.tile(np.repeat(["T", "E"], n // 2), 2),
        }
    )
    X = np.zeros((2 * n, 2, 5), np.float32)
    X[:, 0, 0] = np.arange(2 * n)  # trial id encoded in the signal
    return UnifiedData(X, np.tile([0, 1], n), meta)


@pytest.mark.parametrize("uses_val", [True, False])
def test_cross_session_never_fits_on_test_session(uses_val):
    d = _session_data()
    _Recorder.calls = []
    per, trials = run_cross_session(
        d, lambda s: _Recorder(s, uses_val), "rec", ("T",), ("E",), seeds=(0, 1)
    )
    test_ids = set(np.flatnonzero(d.meta.session == "E"))
    for fit_ids, val_ids in _Recorder.calls:
        assert not (fit_ids | val_ids) & test_ids
        assert bool(val_ids) is uses_val
        assert not fit_ids & val_ids
    assert set(per.subject) == {"bci_iv_2a:01", "bci_iv_2a:02"} and (per.n_trials == 20).all()
    assert len(trials) == 2 * 2 * 20  # subjects x seeds x test trials
    with pytest.raises(ValueError):
        run_cross_session(d, _Recorder, "rec", ("T",), ("T", "E"))


def test_cross_session_tail_validation_is_the_end_of_training():
    d = _session_data()                         # per subject: 20 T trials then 20 E, classes 0/1
    _Recorder.calls = []
    run_cross_session(d, lambda s: _Recorder(s, True), "rec", ("T",), ("E",), seeds=(0, 1),
                      val_split="tail", val_frac=0.2)
    for subj, (fit_ids, val_ids) in zip([0, 0, 1, 1], _Recorder.calls):
        base = 40 * subj
        assert val_ids == set(range(base + 16, base + 20))       # last 2 trials of each class
        assert fit_ids == set(range(base, base + 16))
    assert np.array_equal(tail_holdout(np.array([0, 1, 1, 0, 1]), 0.4),
                          [False, False, False, True, True])
    with pytest.raises(ValueError):
        run_cross_session(d, _Recorder, "rec", ("T",), ("E",), val_split="blocks")


def test_session_split_defaults_and_overrides():
    assert SESSION_SPLITS["bci_iv_2a"] == (("T",), ("E",))
    s = parse_session_split({"bci_iv_2b": {"train": [1, 2], "test": [3]}})
    assert s["bci_iv_2b"] == (("1", "2"), ("3",)) and s["bci_iv_2a"] == (("T",), ("E",))
    m = stratified_holdout(np.array([0] * 10 + [1] * 10), 0.2, 0)
    assert m.sum() == 4 and m[:10].sum() == 2


# ---------- EOG-only control ----------


def _leaky_record(session, subject, leak):
    rec = make_record(
        "bci_iv_2b", subject, session=session, n_trials=24, seed=7 * subject + len(session)
    )
    sf = rec.raw.info["sfreq"]
    data = rec.raw.get_data()
    # the fixture's 0.5 Hz EOG flips phase every 9 s cue, i.e. with the alternating classes:
    # replace it by noise
    data[-3:] = 5e-5 * np.random.RandomState(subject + 31 * len(session)).randn(3, data.shape[1])
    rec.raw._data[:] = data
    if leak:  # right-hand cues come with a horizontal eye movement on EOG1
        for onset, desc in zip(rec.raw.annotations.onset, rec.raw.annotations.description):
            if desc == "right_hand":
                a, b = int((onset + 0.7) * sf), int((onset + 3.5) * sf)
                data[-3, a:b] += 2e-4
        rec.raw._data[:] = data
    return rec


def test_eog_control_detects_leak_and_not_without():
    def recs(leak):
        return [_leaky_record(s, subj, leak) for subj in (1, 2) for s in ("1", "2", "3", "4", "5")]

    leaky, _ = run_eog_control(recs(True), ("1", "2", "3"), ("4", "5"))
    clean, _ = run_eog_control(recs(False), ("1", "2", "3"), ("4", "5"))
    assert leaky.acc.min() > 0.9
    assert clean.acc.mean() < 0.8
    assert set(leaky.subject) == {"bci_iv_2b:01", "bci_iv_2b:02"}


def test_eog_control_needs_eog_channels():
    with pytest.raises(ValueError):
        run_eog_control(
            [make_record("physionet", 1, session=s) for s in ("1", "4")], ("1",), ("4",)
        )


# ---------- statistics ----------


def test_stats_helpers():
    assert list(stats.n_correct_for_test([33.6, 34.0, 33.9999999999])) == [33, 34, 34]
    assert stats.rank_biserial_paired([0.7, 0.8, 0.9], [0.5, 0.5, 0.5]) == 1.0
    assert stats.rank_biserial_paired([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert -1 < stats.rank_biserial_paired([0.6, 0.4, 0.7, 0.5], [0.5, 0.5, 0.5, 0.6]) < 1
    assert stats.above_chance(np.linspace(0.6, 0.9, 12))["p"] < 0.01
    assert stats.above_chance(np.full(5, 0.5))["p"] == 1.0
    rng = np.random.RandomState(0)
    wide = pd.DataFrame({"a": rng.rand(10), "b": rng.rand(10) + 1, "c": rng.rand(10) + 2})
    f = stats.friedman(wide)
    assert f["k"] == 3 and f["p"] < 0.001
    with pytest.raises(ValueError):
        stats.friedman(wide[["a", "b"]])


def _fake_run(path, pipelines, shift, uids, order_seed, new_format=True):
    path.mkdir(parents=True)
    rows = []
    rng = np.random.RandomState(order_seed)
    for p_i, p in enumerate(pipelines):
        for i, u in enumerate(uids):
            acc = 0.55 + 0.03 * i + shift + 0.05 * p_i
            rows.append(
                dict(
                    pipeline=f"{p}|bci_iv_2a",
                    subject=i if not new_format else u,
                    n_trials=144,
                    n_correct=acc * 144,
                    acc=acc,
                    dataset="bci_iv_2a",
                    **({"subject_uid": u} if new_format else {}),
                )
            )
    pd.DataFrame(rows).sample(frac=1, random_state=rng).to_csv(
        path / "per_subject.csv", index=False
    )
    (path / "run_meta.json").write_text(json.dumps({"protocol": "within"}))


def test_compare_unified_matches_subjects_by_uid(tmp_path):
    uids = [f"bci_iv_2a:{i:02d}" for i in range(1, 10)]
    _fake_run(tmp_path / "a", ["csp_lda", "ts_lr"], 0.0, uids, 1)
    _fake_run(
        tmp_path / "b", ["csp_lda"], 0.02, uids, 2
    )  # same subjects, rows shuffled differently
    summ, paired, omni = _script("compare_unified").main(
        [
            "--runs",
            f"hp={tmp_path / 'a'}",
            f"reg={tmp_path / 'b'}",
            "--reference",
            "hp:csp_lda",
            "--out",
            str(tmp_path / "cmp"),
            "--no-figures",
        ]
    )
    r = paired.set_index("condition").loc["reg:csp_lda"]
    assert r.n_pairs == 9 and r.wins == 9 and r.losses == 0 and abs(r.mean_diff - 0.02) < 1e-9
    assert r.rank_biserial == 1.0 and r.p_holm >= r.p
    assert len(omni) == 1 and omni.iloc[0].k == 3
    assert set(summ.condition) == {"hp:csp_lda", "hp:ts_lr", "reg:csp_lda"}
    report = (tmp_path / "cmp" / "report.md").read_text()
    assert "bci_iv_2a" in report and "Holm" in report
    # F14: mean ITR (per subject, cut at zero) is never below the ITR of the mean accuracy
    assert (summ.itr_of_mean_acc <= summ.itr_bits + 1e-12).all() and "ITR of mean acc." in report


def test_compare_unified_reads_old_within_outputs(tmp_path):
    uids = [f"bci_iv_2a:{i:02d}" for i in range(1, 6)]
    _fake_run(tmp_path / "old", ["csp_lda"], 0.0, uids, 1, new_format=False)
    _fake_run(tmp_path / "old2", ["csp_lda"], 0.01, uids, 3, new_format=False)
    _, paired, _ = _script("compare_unified").main(
        [
            "--runs",
            f"x={tmp_path / 'old'}",
            f"y={tmp_path / 'old2'}",
            "--out",
            str(tmp_path / "c"),
            "--no-figures",
        ]
    )
    assert paired.iloc[0].n_pairs == 5


def test_compare_unified_pipeline_filter(tmp_path):
    uids = [f"bci_iv_2a:{i:02d}" for i in range(1, 7)]
    _fake_run(tmp_path / "a", ["csp_lda", "eegnet"], 0.0, uids, 1)
    _fake_run(tmp_path / "b", ["csp_lda", "eegnet"], 0.01, uids, 2)
    cmp = _script("compare_unified")
    summ, paired, _ = cmp.main(
        ["--runs", f"none={tmp_path / 'a'}", f"reg={tmp_path / 'b'}", "--pipelines", "eegnet",
         "--reference", "none:eegnet", "--out", str(tmp_path / "c"), "--no-figures"])
    assert set(summ.condition) == {"none:eegnet", "reg:eegnet"}
    assert list(paired.condition) == ["reg:eegnet"] and list(paired.versus) == ["none:eegnet"]
    with pytest.raises(SystemExit):
        cmp.main(["--runs", f"none={tmp_path / 'a'}", "--pipelines", "shallow",
                  "--out", str(tmp_path / "d"), "--no-figures"])


def test_compare_unified_figure(tmp_path):
    uids = [f"bci_iv_2a:{i:02d}" for i in range(1, 6)]
    _fake_run(tmp_path / "a", ["csp_lda", "ts_lr"], 0.0, uids, 1)
    _script("compare_unified").main(["--runs", f"a={tmp_path / 'a'}", "--out", str(tmp_path / "c")])
    assert (tmp_path / "c" / "per_subject_bci_iv_2a.png").stat().st_size > 1000


# ---------- run_unified.py end to end ----------


def _register_sessions(n_trials=12):
    register_adapter(
        "bci_iv_2a",
        adapter_for("bci_iv_2a", subjects=(1, 2, 3), sessions=("T", "E"), n_trials=n_trials),
    )
    register_adapter(
        "bci_iv_2b",
        adapter_for(
            "bci_iv_2b", subjects=(1, 2, 3), sessions=("1", "2", "3", "4", "5"), n_trials=n_trials
        ),
    )
    register_adapter("physionet", adapter_for("physionet", subjects=(1, 2, 3), n_trials=n_trials))


def test_run_unified_session_mode(tmp_path):
    _register_sessions()
    out = tmp_path / "s"
    _script("run_unified").main(
        [
            "--config",
            "configs/unified/bipolar3_highpass.yaml",
            "--mode",
            "session",
            "--datasets",
            "bci_iv_2a",
            "bci_iv_2b",
            "physionet",
            "--pipelines",
            "csp_lda_k2",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--out",
            str(out),
        ]
    )
    per = pd.read_csv(out / "per_subject.csv")
    assert set(per.dataset) == {"bci_iv_2a", "bci_iv_2b"}  # physionet: one session, skipped
    assert per.subject_uid.str.contains(":").all()
    n_test = per.set_index("subject_uid").n_trials
    assert (n_test.filter(like="bci_iv_2a") == 6).all() and (
        n_test.filter(like="bci_iv_2b") == 24
    ).all()
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["protocol"] == "session" and meta["session_split"]["bci_iv_2a"] == [["T"], ["E"]]
    assert set(meta["provenance"]) >= {"git", "packages", "preproc_code_hash"}
    assert "unseen sessions" in (out / "run.log").read_text()


def test_run_unified_within_saves_uid_and_resume_reuses_parts(tmp_path):
    _register_sessions()
    out = tmp_path / "w"
    args = [
        "--config",
        "configs/unified/bipolar3_highpass.yaml",
        "--datasets",
        "bci_iv_2b",
        "--pipelines",
        "csp_lda",
        "--n-outer",
        "0",
        "--min-val-subjects",
        "1",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--out",
        str(out),
        "--resume",
    ]
    _script("run_unified").main(args)
    per = pd.read_csv(out / "per_subject.csv")
    assert sorted(per.subject_uid) == ["bci_iv_2b:01", "bci_iv_2b:02", "bci_iv_2b:03"]
    assert per.subject.tolist() == sorted(per.subject.tolist())  # old int codes are kept
    parts = list((out / "parts").rglob("*_per.csv"))
    assert len(parts) == 1
    _script("run_unified").main(args)
    assert "done earlier" in (out / "run.log").read_text()
    assert not (out / "per_subject.partial.csv").exists()


def test_run_unified_pooled_stratified_with_cap(tmp_path):
    _register_sessions()
    out = tmp_path / "p"
    _script("run_unified").main(
        [
            "--config",
            "configs/unified/bipolar3_highpass.yaml",
            "--mode",
            "pooled",
            "--stratify",
            "--train-trials-per-subject",
            "8",
            "--n-outer",
            "3",
            "--datasets",
            "bci_iv_2a",
            "bci_iv_2b",
            "physionet",
            "--pipelines",
            "csp_lda",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--out",
            str(out),
        ]
    )
    per = pd.read_csv(out / "per_subject.csv")
    assert len(per) == 9 and per.subject_uid.nunique() == 9
    assert "(" in (out / "run.log").read_text()


def test_run_unified_eog_control_flag(tmp_path):
    _register_sessions(n_trials=16)
    out = tmp_path / "e"
    _script("run_unified").main(
        ["--config", "configs/unified/bipolar3_highpass.yaml", "--mode", "session", "--eog-control",
         "--datasets", "bci_iv_2b", "physionet", "--pipelines", "csp_lda_k2",
         "--cache-dir", str(tmp_path / "cache"), "--out", str(out)])
    verdict = pd.read_csv(out / "eog_control" / "verdict.csv")
    assert list(verdict.dataset) == ["bci_iv_2b"]  # physionet: no EOG / one session, skipped
    assert {"mean_acc", "p_group", "n_subjects_significant", "leak"} <= set(verdict.columns)
    per = pd.read_csv(out / "eog_control" / "per_subject.csv")
    assert per.subject_uid.str.startswith("bci_iv_2b:").all() and len(per) == 3
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["eog_control"][0]["dataset"] == "bci_iv_2b"
    assert "EOG control [bci_iv_2b]" in (out / "run.log").read_text()


def test_dataset_overrides_apply_per_dataset():
    mod = _script("run_unified")
    base = {"eog": "regression_eog", "montage": "common22"}
    assert (
        mod.dataset_cfg_for("physionet", base, {"physionet": {"eog": "regression_proxy"}})["eog"]
        == "regression_proxy"
    )
    assert (
        mod.dataset_cfg_for("bci_iv_2a", base, {"physionet": {"eog": "regression_proxy"}}) == base
    )
    assert mod.dataset_cfg_for("bci_iv_2a", base, None) == base


# ---------- provenance ----------


def test_code_hash_changes_with_code(tmp_path):
    (tmp_path / "pkg").mkdir()
    f = tmp_path / "pkg" / "m.py"
    f.write_text("x = 1\n")
    h1 = code_hash(("pkg",), root=tmp_path)
    f.write_text("x = 2\n")
    assert code_hash(("pkg",), root=tmp_path) != h1
    p = provenance()
    assert p["packages"]["numpy"] and len(p["preproc_code_hash"]) == 10


def test_preproc_hash_covers_physionet_loader_files():
    from src.eval.provenance import PREPROC_MODULES, PREPROC_PACKAGES
    loader_files = {"src/data/loader.py", "src/data/loading.py", "src/data/subjects.py"}
    assert loader_files <= set(PREPROC_MODULES)
    assert {"mne", "moabb"} <= set(PREPROC_PACKAGES)


def test_predicted_labels_follow_classes_seen_in_training():
    from src.eval.nlnso import predicted_labels
    from src.eval.pipelines import SklearnPipeline
    rng = np.random.RandomState(0)
    X, y = rng.randn(60, 3, 200), np.repeat([1, 2], 30)   # class 0 never seen in training
    X[y == 2, 0] *= 3
    pipe = SklearnPipeline("ts_lr").fit(X, y)
    pred = predicted_labels(pipe, pipe.predict_proba(X))
    assert set(pred) <= {1, 2} and (pred == y).mean() > 0.8   # argmax alone gave accuracy 0


def test_eog_control_cross_subject_detects_a_shared_gaze_mapping():
    from src.eval.eog_control import run_eog_control_cross_subject

    def recs(leak):
        return [_leaky_record(s, subj, leak) for subj in (1, 2, 3) for s in ("1", "2")]

    leaky, _ = run_eog_control_cross_subject(recs(True))
    clean, _ = run_eog_control_cross_subject(recs(False))
    assert leaky.acc.min() > 0.9 and clean.acc.mean() < 0.8
    assert set(leaky.subject) == {f"bci_iv_2b:0{i}" for i in (1, 2, 3)}


def test_deterministic_flag_sets_torch_switches(monkeypatch):
    import torch

    from src.eval.pipelines import set_deterministic
    was = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
           torch.are_deterministic_algorithms_enabled())
    try:
        set_deterministic()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = was[:2]
        torch.use_deterministic_algorithms(was[2])


def test_portable_paths_hide_repo_and_home(tmp_path):
    from src.eval.provenance import portable_paths
    root, home = tmp_path / "home" / "me" / "repo", tmp_path / "home" / "me"
    meta = {"out": f"{root}/results/x", "data_dir": f"{home}/data/eegmmidb",
            "origins": [f"{home}/mne/A01T.mat"], "n": 3}
    p = portable_paths(meta, root=root, home=home)
    assert p == {"out": "./results/x", "data_dir": "~/data/eegmmidb",
                 "origins": ["~/mne/A01T.mat"], "n": 3}


def test_git_state_reports_untracked_code_as_dirty():
    from src.eval import provenance as pv
    calls = []

    def fake(*args):
        calls.append(args)
        return "?? src/new_module.py" if "--untracked-files=all" in args else ""
    orig, pv._git = pv._git, fake
    try:
        assert pv.git_state()["dirty"] is True
    finally:
        pv._git = orig
    assert any(set(pv.CODE_DIRS) <= set(c) for c in calls)


def test_git_state_records_tags_on_head():
    from src.eval import provenance as pv

    def fake(*args):
        return "paper-frozen-v1\nother" if args[:2] == ("tag", "--points-at") else ""
    orig, pv._git = pv._git, fake
    try:
        assert pv.git_state()["tags"] == ["paper-frozen-v1", "other"]
    finally:
        pv._git = orig
