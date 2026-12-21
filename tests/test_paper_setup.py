"""Server setup for the paper: preflight (versions, data), smoke mode, --subjects. No network."""

import importlib.util
import os
import pathlib
import shlex
import subprocess

import pandas as pd

from src.datasets import register_adapter
from tests.synthetic_datasets import adapter_for


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pinned_versions_match_this_environment():
    fd = _script("fetch_data")
    pinned = fd.pinned_versions()
    assert pinned["mne"] and pinned["torch"] and "numpy" in pinned
    assert fd.check_versions({"mne": pinned["mne"]}) == []  # the tested environment passes
    errs = fd.check_versions({"mne": "0.0.1", "numpy": "0.0.1"})  # mne strict, numpy only warned
    assert len(errs) == 1 and errs[0].startswith("mne")
    assert any("not installed" in e for e in fd.check_versions({"no-such-package-xyz": "1"}))


def test_bnci_status_counts_complete_subjects(tmp_path):
    fd = _script("fetch_data")
    d = tmp_path / "MNE-bnci-data" / "x"
    d.mkdir(parents=True)
    for s in range(1, 10):
        (d / f"A{s:02d}T.mat").touch(), (d / f"A{s:02d}E.mat").touch()
    (d / "B01T.mat").touch()
    counts, problems = fd.bnci_status(str(tmp_path))
    assert counts == {"bci_iv_2a": 9, "bci_iv_2b": 0}
    assert len(problems) == 1 and "bci_iv_2b" in problems[0]
    assert fd.bnci_status(str(tmp_path / "missing"))[1]


def test_physionet_status_needs_all_imagery_runs(tmp_path):
    fd = _script("fetch_data")
    for s in range(1, 110):
        d = tmp_path / f"S{s:03d}"
        d.mkdir()
        runs = fd.PHYSIONET_RUNS if s <= 106 else ("R04", "R08", "R12")  # 3 without hands/feet runs
        for r in runs:
            (d / f"S{s:03d}{r}.edf").touch()
    n, problems = fd.physionet_status(str(tmp_path))
    assert n == 106 and problems == []
    n, problems = fd.physionet_status(str(tmp_path), runs=("R04", "R08", "R12", "R03"))
    assert n == 0 and problems
    assert fd.physionet_status(None)[1]


def _night(tmp_path, **env):
    e = {**os.environ, "DRY_RUN": "1", **env}
    e.pop("ROOT", None)
    r = subprocess.run(
        ["bash", "scripts/run_paper_night.sh"],
        capture_output=True,
        text=True,
        env=e,
        cwd=pathlib.Path.cwd(),
    )
    assert r.returncode == 0, r.stderr
    return [shlex.split(x) for x in r.stdout.splitlines() if x.startswith("python ")]


def test_smoke_mode_is_small_and_separate(tmp_path):
    cmds = _night(tmp_path, SMOKE="1")
    unified = [c for c in cmds if c[1] == "scripts/run_unified.py"]
    assert unified and all("--subjects" in c for c in unified)
    for c in unified:
        i = c.index("--seeds")
        assert c[i + 1] == "0" and c[i + 2].startswith("--")
        assert c[c.index("--epochs") + 1] == "1"
        assert c[c.index("--out") + 1].startswith("results/paper_smoke/")
    eog = [c for c in cmds if c[1] == "scripts/run_eog_control.py"]
    assert eog and "--subjects" in eog[0]
    full = _night(tmp_path)
    assert not any("--subjects" in c for c in full)
    assert all(c[c.index("--out") + 1].startswith("results/paper/") for c in full if "--out" in c)


def test_run_unified_subjects_flag(tmp_path):
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1, 2, 3, 4, 5), n_trials=12))
    out = tmp_path / "o"
    _script("run_unified").main(
        [
            "--config",
            "configs/unified/bipolar3_highpass.yaml",
            "--datasets",
            "bci_iv_2b",
            "--pipelines",
            "csp_lda",
            "--n-outer",
            "3",
            "--subjects",
            "1",
            "3",
            "5",
            "--cache-dir",
            str(tmp_path / "c"),
            "--out",
            str(out),
        ]
    )
    per = pd.read_csv(out / "per_subject.csv")
    assert sorted(per.subject_uid) == ["bci_iv_2b:01", "bci_iv_2b:03", "bci_iv_2b:05"]
