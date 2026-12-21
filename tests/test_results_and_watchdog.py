"""Saved models next to (fold, seed) checkpoints, collect_results.py, night_watchdog.sh."""
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src.eval.resume import FoldStore

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TorchPipe:
    def __init__(self):
        self.model = torch.nn.Linear(4, 2)
        self.lr, self.epochs, self.build = 1e-3, 5, lambda *a: None   # build: not picklable on purpose
        self.history_ = pd.DataFrame({"epoch": [0, 1], "val_loss": [0.7, 0.6]})


def test_put_model_saves_torch_state_and_sklearn_objects(tmp_path):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    store = FoldStore(tmp_path / "x_folds")
    proba = np.array([[0.2, 0.8], [0.6, 0.4]])
    store.put_model("fold0_seed1", _TorchPipe(), proba, y=[1, 0], subject=[3, 3])
    d = torch.load(tmp_path / "x_folds" / "models" / "fold0_seed1.pt", weights_only=False)
    assert set(d["state_dict"]) == {"weight", "bias"} and d["hparams"]["lr"] == 1e-3
    assert np.allclose(d["proba"], proba) and list(d["y"]) == [1, 0] and d["history"]["epoch"] == [0, 1]
    lda = LinearDiscriminantAnalysis().fit(np.random.randn(20, 3), np.r_[np.zeros(10), np.ones(10)])
    store.put_model("s01_seed0", lda, proba)
    j = joblib.load(tmp_path / "x_folds" / "models" / "s01_seed0.joblib")
    assert j["model"].predict(np.zeros((1, 3))).shape == (1,) and np.allclose(j["proba"], proba)
    assert len(store) == 0   # models are not trial checkpoints


def test_put_model_never_fails_the_run(tmp_path, monkeypatch):
    store = FoldStore(tmp_path / "x_folds")

    class Bad:
        def __reduce__(self):
            raise TypeError("cannot pickle")

    with pytest.warns(UserWarning, match="not saved"):
        store.put_model("fold0_seed0", Bad(), np.zeros((1, 2)))
    monkeypatch.setenv("MI_SAVE_MODELS", "0")
    store.put_model("fold1_seed0", _TorchPipe(), np.zeros((1, 2)))
    assert not (tmp_path / "x_folds" / "models" / "fold1_seed0.pt").exists()


def test_collect_results_stacks_every_csv_with_run_and_path(tmp_path):
    cr = _script("collect_results")
    root = tmp_path / "paper"
    for run, acc in (("session_a", 0.7), ("within_b", 0.6)):
        (root / run / "history").mkdir(parents=True)
        pd.DataFrame({"pipeline": ["eegnet"], "acc": [acc]}).to_csv(root / run / "summary.csv", index=False)
        pd.DataFrame({"subject": [1, 2], "acc": [acc, acc]}).to_csv(root / run / "per_subject.csv", index=False)
        pd.DataFrame({"epoch": [0, 1]}).to_csv(root / run / "history" / "eegnet_x.csv", index=False)
        (root / run / "run_meta.json").write_text(json.dumps({"args": {"mode": run.split("_")[0]}}))
        models = root / run / "parts" / "h1" / "eegnet_x_folds" / "models"
        models.mkdir(parents=True)
        (models / "fold0_seed2.pt").write_bytes(b"x")
        # parts are not collected (per_subject already holds the rows)
        pd.DataFrame({"a": [1]}).to_csv(root / run / "parts" / "h1" / "eegnet_x_per.csv", index=False)
    (root / "compare_x").mkdir()
    (root / "compare_x" / "report.md").write_text("# report")
    (root / "status.tsv").write_text("a\t2026-01-01 00:00:00\t2026-01-01 00:01:00\t1\n"
                                     "a@retry1\t2026-01-01 00:01:00\t2026-01-01 00:02:00\t0\n")
    counts = cr.main(["--root", str(root)]) or cr.collect(root)
    con = sqlite3.connect(root / "all_results.sqlite")
    s = pd.read_sql("select * from summary order by source_run", con)
    assert list(s.source_run) == ["session_a", "within_b"] and list(s.acc) == [0.7, 0.6]
    assert pd.read_sql("select count(*) n from per_subject", con).n[0] == 4
    assert pd.read_sql("select count(*) n from history", con).n[0] == 4
    assert "eegnet_x_per" not in {r[0] for r in con.execute("select name from sqlite_master")}
    r = pd.read_sql("select * from runs order by run", con)
    assert list(r["args.mode"]) == ["session", "within"]
    m = pd.read_sql("select * from models", con)
    assert set(m.label) == {"eegnet_x"} and set(m.unit) == {"fold0"} and set(m.seed) == {2}
    f = pd.read_sql("select path, text from files where path like '%report.md'", con)
    assert f.text[0] == "# report"
    assert len(pd.read_sql("select * from status", con)) == 2
    idx = (root / "INDEX.md").read_text()
    assert "`summary` | 2" in idx and "failed (last attempt): none" in idx
    assert counts


def _fake_repo(tmp_path, night_body):
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "night_watchdog.sh", tmp_path / "scripts")
    (tmp_path / "scripts" / "run_paper_night.sh").write_text(night_body)
    return tmp_path


def test_watchdog_restarts_a_crashed_run_until_all_done(tmp_path):
    repo = _fake_repo(tmp_path, 'mkdir -p "$ROOT"; n=$(cat "$ROOT/n" 2>/dev/null || echo 0); '
                                'echo $((n+1)) > "$ROOT/n"; [ "$n" -ge 2 ] || exit 9; echo "##### ALL DONE"\n')
    env = {"PATH": "/usr/bin:/bin", "ROOT": "res", "CHECK_MIN": "1", "MAX_RESTARTS": "5"}
    r = subprocess.run(["bash", "scripts/night_watchdog.sh"], cwd=repo, env=env, capture_output=True,
                       text=True, timeout=300)
    wlog = (repo / "res" / "watchdog.log").read_text()
    assert (repo / "res" / "n").read_text().strip() == "3", r.stdout + r.stderr
    assert wlog.count("died (exit 9)") == 2 and "attempt 3 finished" in wlog
    assert sorted(p.name for p in (repo / "res").glob("night_attempt*.log")) == [
        "night_attempt1.log", "night_attempt2.log", "night_attempt3.log"]
    assert not (repo / "res" / "watchdog.pid").exists()


def test_watchdog_does_not_restart_on_setup_errors(tmp_path):
    repo = _fake_repo(tmp_path, 'echo "##### configuration not frozen: tag HEAD"; exit 1\n')
    env = {"PATH": "/usr/bin:/bin", "ROOT": "res", "CHECK_MIN": "1"}
    subprocess.run(["bash", "scripts/night_watchdog.sh"], cwd=repo, env=env, timeout=120)
    wlog = (repo / "res" / "watchdog.log").read_text()
    assert "setup error" in wlog and "attempt 2" not in wlog


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
