"""FBCSP, training curves in run_unified, the SMR analysis and the fixed augmentation.
Synthetic data."""

import importlib.util
import pathlib

import mne
import numpy as np
import pandas as pd
import pytest

from src.data.augmentation import build_augmented_dataset, time_warp_epochs
from src.datasets import register_adapter
from src.eval.pipelines import FBCSP, FBCSP_BANDS_MU_BETA, make_registry
from tests.synthetic_datasets import adapter_for


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rhythm_data(n, n_ch, freqs, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(560) / 160
    y = np.arange(n) % len(freqs)
    X = rng.randn(n, n_ch, 560)
    for c, f in enumerate(freqs):
        X[y == c, c] += 1.5 * np.sin(2 * np.pi * f * t + rng.rand())
    return X, y


# ---------- FBCSP ----------


def test_fbcsp_binary_and_four_classes():
    X, y = _rhythm_data(120, 3, (10, 22))
    reg = make_registry()
    for name in ("fbcsp", "fbcsp_mu_beta"):
        p = reg[name](0).fit(X[:80], y[:80])
        assert (p.predict_proba(X[80:]).argmax(1) == y[80:]).mean() > 0.9
        assert p.uses_val is False
    X4, y4 = _rhythm_data(200, 6, (9, 12, 20, 26))
    p = FBCSP().fit(X4[:120], y4[:120])
    assert (p.classes_[p.predict_proba(X4[120:]).argmax(1)] == y4[120:]).mean() > 0.9
    assert len(p.csps_) == 9 and len(FBCSP(bands=FBCSP_BANDS_MU_BETA).bands) == 6


def test_fbcsp_is_deterministic_and_trialwise():
    X, y = _rhythm_data(80, 3, (10, 22))
    a = FBCSP(seed=1).fit(X[:60], y[:60]).predict_proba(X[60:])
    b = FBCSP(seed=1).fit(X[:60], y[:60]).predict_proba(X[60:])
    assert np.allclose(a, b)
    # filtering is per trial: predicting one trial alone gives the same answer as in a batch
    p = FBCSP(seed=1).fit(X[:60], y[:60])
    assert np.allclose(p.predict_proba(X[60:61]), p.predict_proba(X[60:])[:1])


# ---------- training curves ----------


def test_run_unified_saves_training_history(tmp_path):
    register_adapter(
        "bci_iv_2b",
        adapter_for("bci_iv_2b", subjects=(1, 2, 3, 4), sessions=("1", "4"), n_trials=12),
    )
    out = tmp_path / "w"
    args = [
        "--config",
        "configs/unified/bipolar3_highpass.yaml",
        "--datasets",
        "bci_iv_2b",
        "--pipelines",
        "eegnet",
        "csp_lda",
        "--n-outer",
        "2",
        "--epochs",
        "3",
        "--resume",
        "--cache-dir",
        str(tmp_path / "c"),
        "--out",
        str(out),
    ]
    _script("run_unified").main(args)
    h = pd.read_csv(out / "history" / "eegnet_bci_iv_2b.csv")
    assert {"epoch", "train_loss", "val_loss", "best_epoch", "fold", "seed", "pipeline"} <= set(
        h.columns
    )
    assert sorted(h.fold.unique()) == [0, 1] and h.epoch.max() == 2
    assert not (out / "history" / "csp_lda_bci_iv_2b.csv").exists()  # no curves for sklearn models
    s_out = tmp_path / "s"
    _script("run_unified").main(
        [
            "--config",
            "configs/unified/bipolar3_highpass.yaml",
            "--mode",
            "session",
            "--datasets",
            "bci_iv_2b",
            "--pipelines",
            "eegnet",
            "--epochs",
            "2",
            "--cache-dir",
            str(tmp_path / "c"),
            "--out",
            str(s_out),
        ]
    )
    hs = pd.read_csv(s_out / "history" / "eegnet_bci_iv_2b.csv")
    assert hs.subject.nunique() == 4


# ---------- SMR analysis ----------

SMR_CH = ["C3..", "Fc3.", "Cp3.", "C1..", "C5..", "C4..", "Fc4.", "Cp4.", "C2..", "C6.."]


def _rest_edf(path, amp, seed):
    rng = np.random.RandomState(seed)
    sf, n = 160.0, 160 * 60
    t = np.arange(n) / sf
    data = rng.randn(len(SMR_CH), n) * 1e-5
    data[[0, 5]] += amp * 1e-5 * np.sin(2 * np.pi * 11 * t)  # mu rhythm on C3, C4 only
    raw = mne.io.RawArray(data, mne.create_info(SMR_CH, sf, "eeg"), verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose=False)


def test_smr_analysis_tracks_rhythm_and_correlates(tmp_path):
    amps = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for s, amp in enumerate(amps, start=1):
        _rest_edf(tmp_path / "pn" / f"S{s:03d}" / f"S{s:03d}R01.edf", amp, s)
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(
        {
            "pipeline": "ts_lr|physionet",
            "subject_uid": [f"physionet:{s:02d}" for s in range(1, 8)],
            "acc": np.linspace(0.55, 0.8, 7),
            "n_trials": 45,
            "n_correct": 30,
            "dataset": "physionet",
        }
    ).to_csv(run / "per_subject.csv", index=False)
    smr, corr = _script("smr_analysis").main(
        ["--data-dir", str(tmp_path / "pn"), "--runs", f"w={run}", "--out", str(tmp_path / "o")]
    )
    assert len(smr) == 7 and smr.smr.is_monotonic_increasing
    assert corr.loc[0, "condition"] == "w:ts_lr" and corr.loc[0, "spearman"] > 0.9
    for f in ("smr_per_subject.csv", "correlations.csv", "report.md", "smr_scatter.png"):
        assert (tmp_path / "o" / f).exists()


def test_smr_analysis_needs_rest_run(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        _script("smr_analysis").main(
            [
                "--data-dir",
                str(tmp_path / "empty"),
                "--runs",
                f"w={tmp_path}",
                "--out",
                str(tmp_path / "o"),
            ]
        )


# ---------- augmentation (fixed) ----------


def test_time_warp_changes_frequency_by_the_factor():
    t = np.linspace(0, 4, 640, endpoint=False)
    x = np.sin(2 * np.pi * 10 * t)[None, None, :].astype(np.float32)
    f = np.fft.rfftfreq(640, 1 / 160)
    for s, expected in ((0.8, 8.0), (1.0, 10.0), (1.2, 12.0)):
        y = time_warp_epochs(x, (s, s), np.random.default_rng(0))
        assert y.shape == x.shape and f[np.argmax(np.abs(np.fft.rfft(y[0, 0])))] == expected


def test_augmented_dataset_adds_only_warped_epochs():
    X = np.random.randn(10, 2, 100).astype(np.float32)
    y = np.arange(10) % 2
    cfg = {
        "augmentation": {
            "enabled": True,
            "gaussian_noise": False,
            "time_warp": True,
            "time_warp_prob": 0.5,
        }
    }
    Xa, ya = build_augmented_dataset(X, y, 100, cfg, seed=1)
    n_added = len(Xa) - len(X)
    assert 0 < n_added < len(X) and len(ya) == len(Xa)
    for i in range(n_added):  # every added epoch is a changed copy, never an unwarped duplicate
        assert not any(np.allclose(Xa[len(X) + i], x) for x in X)
    off = {"augmentation": {"enabled": False}}
    assert build_augmented_dataset(X, y, 100, off)[0] is X
