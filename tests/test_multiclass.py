"""Full (multi-class) classification next to the binary default: config, loaders, metrics, scripts.
Synthetic data only."""

import importlib.util
import json
import pathlib

import mne
import numpy as np
import pandas as pd
import pytest

from src.datasets import DatasetConfig, load_dataset, register_adapter
from src.datasets.physionet import cues_for_run, load_physionet
from src.eval.eog_control import eog_features
from src.eval.nlnso import aggregate_trials
from tests.synthetic_datasets import adapter_for, make_record
from tests.test_adapter_physionet import _edf

CFG4 = "configs/unified/common22_4class.yaml"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- PhysioNet: T1 / T2 depend on the run ----------


def test_physionet_cue_meaning_depends_on_run():
    for run in ("R03", "R04", "R07", "R08", "R11", "R12"):
        assert cues_for_run(run) == {"T1": "left_hand", "T2": "right_hand"}
    for run in ("R05", "R06", "R09", "R10", "R13", "R14", "r06"):
        assert cues_for_run(run) == {"T1": "both_fists", "T2": "feet"}


def test_physionet_adapter_names_hands_feet_runs(tmp_path):
    for run in ("R04", "R06"):
        _edf(tmp_path / "S001" / f"S001{run}.edf", 160.0)
    (rec,) = load_physionet(
        DatasetConfig(
            data_dir=str(tmp_path), physionet_exclude="none", physionet_runs=("R04", "R06")
        )
    )
    desc = list(rec.raw.annotations.description)
    assert desc == ["left_hand", "right_hand", "both_fists", "feet"]  # T0 dropped, T1/T2 by run
    assert list(rec.trials.run) == ["R04", "R04", "R06", "R06"]


# ---------- loader: classes from the config ----------


def test_binary_default_unchanged_and_four_classes_on_2a():
    register_adapter("bci_iv_2a", adapter_for("bci_iv_2a", subjects=(1, 2), n_trials=16))
    binary = load_dataset("bci_iv_2a", DatasetConfig(montage="bipolar3", eog="none"))
    assert set(binary.y) == {0, 1} and len(binary.y) == 2 * 8
    assert binary.info["class_names"] == ["left_hand", "right_hand"]
    assert binary.info["rejected"]["other_class"] == 2 * 8  # feet and tongue dropped
    full = load_dataset(
        "bci_iv_2a",
        DatasetConfig(
            montage="bipolar3", eog="none", classes=("left_hand", "right_hand", "feet", "tongue")
        ),
    )
    assert (
        np.bincount(full.y).tolist() == [8, 8, 8, 8] and full.info["rejected"]["other_class"] == 0
    )
    assert full.info["class_names"] == ["left_hand", "right_hand", "feet", "tongue"]
    assert (full.y[full.y < 2] == binary.y).all()
    # same trials before normalization (z-scoring uses all kept trials, so it differs after)
    kw = dict(montage="bipolar3", eog="none", normalization="none")
    raw_bin = load_dataset("bci_iv_2a", DatasetConfig(**kw))
    raw_full = load_dataset(
        "bci_iv_2a", DatasetConfig(**kw, classes=("left_hand", "right_hand", "feet", "tongue"))
    )
    assert np.allclose(raw_full.X[raw_full.y < 2], raw_bin.X)


def test_class_order_defines_labels_and_bad_classes_raise():
    register_adapter("bci_iv_2a", adapter_for("bci_iv_2a", subjects=(1,), n_trials=8))
    d = load_dataset(
        "bci_iv_2a", DatasetConfig(montage="bipolar3", eog="none", classes=("tongue", "feet"))
    )
    assert d.info["class_names"] == ["tongue", "feet"] and set(d.y) == {0, 1}
    for bad in (("left_hand",), ("left_hand", "left_hand"), ("left_hand", "elbow")):
        with pytest.raises(ValueError):
            load_dataset("bci_iv_2a", DatasetConfig(montage="bipolar3", eog="none", classes=bad))
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1,), n_trials=8))
    with pytest.raises(ValueError, match="no trials of classes"):  # 2b has no feet
        load_dataset(
            "bci_iv_2b",
            DatasetConfig(
                montage="bipolar3", eog="none", classes=("left_hand", "right_hand", "feet")
            ),
        )


# ---------- metrics ----------


def test_aggregate_trials_kappa_and_balanced_accuracy():
    y = [0, 1, 2, 3] * 3
    rows = [
        ("p", "s1", 0, seed, t, t if i < 8 else (t + 1) % 4, 0.5)
        for seed in (0, 1)
        for i, t in enumerate(y)
    ]
    per, _ = aggregate_trials(rows)
    r = per.iloc[0]
    assert r.acc == pytest.approx(8 / 12) and r.bal_acc == pytest.approx(8 / 12)
    # kappa = (po - pe) / (1 - pe), pe = 1/4 with uniform marginals
    assert r.kappa == pytest.approx((8 / 12 - 0.25) / 0.75)


def test_eog_features_multiclass_labels():
    rec = make_record("bci_iv_2a", 1, n_trials=8)
    X, y = eog_features(rec, classes=("left_hand", "right_hand", "feet", "tongue"))
    assert y.tolist() == [0, 1, 2, 3, 0, 1, 2, 3] and X.shape == (8, 6)
    _, yb = eog_features(rec)
    assert yb.tolist() == [0, 1, 0, 1]


# ---------- scripts ----------


def _register_2a_sessions(n_trials=16):
    register_adapter(
        "bci_iv_2a",
        adapter_for("bci_iv_2a", subjects=(1, 2, 3), sessions=("T", "E"), n_trials=n_trials),
    )


def test_run_unified_four_classes_session_and_compare(tmp_path):
    _register_2a_sessions()
    full, binary = tmp_path / "full", tmp_path / "bin"
    common = [
        "--mode",
        "session",
        "--datasets",
        "bci_iv_2a",
        "--pipelines",
        "csp_lda",
        "ts_lr",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    _script("run_unified").main(["--config", CFG4, "--eog-control", "--out", str(full), *common])
    _script("run_unified").main(
        ["--config", "configs/unified/common22_regression.yaml", "--out", str(binary), *common]
    )
    per = pd.read_csv(full / "per_subject.csv")
    assert {"kappa", "bal_acc", "subject_uid"} <= set(per.columns) and (per.n_trials == 16).all()
    meta = json.loads((full / "run_meta.json").read_text())
    assert meta["info"]["bci_iv_2a"]["class_names"] == ["left_hand", "right_hand", "feet", "tongue"]
    assert meta["eog_control"][0]["dataset"] == "bci_iv_2a"
    trials = pd.read_csv(full / "per_trial.csv")
    assert set(trials.y) == {0, 1, 2, 3} and trials.pred.between(0, 3).all()

    summ, paired, _ = _script("compare_unified").main(
        ["--runs", f"bin={binary}", f"full={full}", "--out", str(tmp_path / "cmp"), "--no-figures"]
    )
    s = summ.set_index("condition")
    assert s.loc["full:csp_lda", "n_classes"] == 4 and s.loc["bin:csp_lda", "n_classes"] == 2
    assert s.loc["full:csp_lda", "chance"] == 0.25 and s.loc["bin:csp_lda", "chance"] == 0.5
    assert s.loc["full:csp_lda", "subject_threshold"] < s.loc["bin:csp_lda", "subject_threshold"]
    # paired tests never mix numbers of classes
    assert len(paired) and (paired.condition.str[:4] == paired.versus.str[:4]).all()
    assert "not comparable" in (tmp_path / "cmp" / "report.md").read_text()


def test_pooled_refuses_different_class_sets(tmp_path):
    _register_2a_sessions(n_trials=8)

    def physionet_four(cfg):  # synthetic PhysioNet with the hands / feet classes too
        recs = []
        for s in (1, 2, 3):
            rec = make_record("physionet", s, n_trials=8)
            names = ["left_hand", "right_hand", "both_fists", "feet"] * 2
            a = rec.raw.annotations
            rec.raw.set_annotations(mne.Annotations(a.onset, a.duration, names))
            recs.append(rec)
        return recs

    register_adapter("physionet", physionet_four)
    with pytest.raises(SystemExit, match="same classes"):
        _script("run_unified").main(
            [
                "--config",
                CFG4,
                "--mode",
                "pooled",
                "--datasets",
                "physionet",
                "bci_iv_2a",
                "--pipelines",
                "csp_lda",
                "--n-outer",
                "2",
                "--cache-dir",
                str(tmp_path / "cache"),
                "--out",
                str(tmp_path / "p"),
            ]
        )
    out = tmp_path / "w"
    _script("run_unified").main(
        [
            "--config",
            CFG4,
            "--mode",
            "within",
            "--datasets",
            "physionet",
            "--pipelines",
            "ts_lr",
            "--n-outer",
            "3",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--out",
            str(out),
        ]
    )
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["info"]["physionet"]["class_names"] == [
        "left_hand",
        "right_hand",
        "both_fists",
        "feet",
    ]
