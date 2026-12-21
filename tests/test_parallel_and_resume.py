"""Training on a GPU-sized budget: early stopping, weight decay, (fold, seed) checkpoints, atomic
epoch cache, --prepare-only, the parallel queue. Synthetic data, CPU."""

import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from src.datasets import register_adapter
from src.datasets.contract import UnifiedData
from src.eval.nlnso import run_nlnso
from src.eval.pipelines import make_registry
from src.eval.resume import FoldStore
from src.eval.sessions import run_cross_session
from src.eval.unified import run_unified
from tests.synthetic_datasets import adapter_for


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data(n=60, c=3, t=64, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, c, t).astype(np.float32)
    y = np.tile([0, 1], n // 2)
    X[y == 1, 0] += 0.5
    return X, y


# ---------- early stopping and regularization ----------


def test_patience_stops_early_and_restores_best_epoch():
    X, y = _data()
    reg = make_registry(epochs=40, device="cpu", patience=3)
    pipe = reg["eegnet"](0).fit(X[:40], y[:40], X[40:], y[40:])
    if pipe.stopped_epoch_ is not None:
        assert len(pipe.history_) == pipe.stopped_epoch_ + 1 < 40
        assert pipe.stopped_epoch_ - pipe.best_epoch_ == 3
    best = pipe.history_.val_loss.min()
    assert pipe.val_loss_ == pytest.approx(best)
    full = make_registry(epochs=6, device="cpu")["eegnet"](0).fit(X[:40], y[:40], X[40:], y[40:])
    assert len(full.history_) == 6 and full.stopped_epoch_ is None
    with pytest.raises(ValueError):
        make_registry(patience=0)["eegnet"](0)


def test_patience_triggers_on_flat_validation():
    X, y = _data()
    Xv = np.zeros((10, 3, 64), np.float32)  # constant validation: loss never improves after a while
    pipe = make_registry(epochs=50, device="cpu", patience=2)["eegnet"](0).fit(
        X, y, Xv, np.tile([0, 1], 5)
    )
    assert pipe.stopped_epoch_ is not None and len(pipe.history_) < 50


def test_registry_passes_regularization_to_deep_models_only():
    reg = make_registry(epochs=3, device="cpu", patience=4, weight_decay=1e-4)
    for name in ("eegnet", "eegnet_maxnorm", "shallow"):
        p = reg[name](0)
        assert p.wd == 1e-4 and p.patience == 4 and p.epochs == 3
    assert not hasattr(reg["csp_lda"](0), "wd")


def test_same_seed_same_result_with_data_on_device():
    X, y = _data()
    reg = make_registry(epochs=3, device="cpu")
    a = reg["eegnet"](1).fit(X[:40], y[:40], X[40:], y[40:]).predict_proba(X[40:])
    b = reg["eegnet"](1).fit(X[:40], y[:40], X[40:], y[40:]).predict_proba(X[40:])
    assert np.allclose(a, b)


# ---------- (fold, seed) checkpoints ----------


class _Counting:
    fits = 0

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y, Xv, yv):
        _Counting.fits += 1
        return self

    def predict_proba(self, X):
        p = np.full((len(X), 2), 0.5)
        p[:, 1] += 0.01 * (self.seed + 1)
        return p


class _Exploding(_Counting):
    def fit(self, *a):
        raise AssertionError("must be loaded from the checkpoint, not trained")


def test_fold_store_roundtrip(tmp_path):
    st = FoldStore(tmp_path / "s")
    rows = [("p|x", 3, 0, 1, 1, 0, 0.25), ("p|x", "bci_iv_2a:01", 0, 1, 0, 0, 0.5)]
    st.put("fold0_seed1", rows)
    assert st.get("fold0_seed1") == rows and st.get("nope") is None and len(st) == 1
    assert not list((tmp_path / "s").glob("*.tmp"))


def test_run_nlnso_resumes_from_fold_checkpoints(tmp_path):
    X, y = _data(90)
    subj = np.repeat(np.arange(9), 10)
    st = FoldStore(tmp_path / "f")
    _Counting.fits = 0
    per1, tr1 = run_nlnso(X, y, subj, _Counting, "c", n_outer=3, seeds=(0, 1), store=st)
    assert _Counting.fits == 6 and len(st) == 6
    per2, tr2 = run_nlnso(X, y, subj, _Exploding, "c", n_outer=3, seeds=(0, 1), store=st)
    pd.testing.assert_frame_equal(per1, per2)
    sorted(st.dir.glob("*.csv"))[0].unlink()  # one unit lost in a crash
    _Counting.fits = 0
    per3, _ = run_nlnso(X, y, subj, _Counting, "c", n_outer=3, seeds=(0, 1), store=st)
    assert _Counting.fits == 1
    pd.testing.assert_frame_equal(per1, per3)


def test_run_unified_and_cross_session_use_the_store(tmp_path):
    n = 80
    meta = pd.DataFrame(
        {
            "dataset": np.repeat(["a", "b"], n // 2),
            "subject_uid": [
                f"{d}:{i % 4}" for d, i in zip(np.repeat(["a", "b"], n // 2), range(n))
            ],
            "session": np.where((np.arange(n) // 4) % 2 == 0, "T", "E"),
        }
    )
    X, y = _data(n)
    data = UnifiedData(X, y, meta)
    st = FoldStore(tmp_path / "u")
    _Counting.fits = 0
    a, _ = run_unified(data, "pooled", _Counting, "c", n_outer=4, store=st)
    fits = _Counting.fits
    b, _ = run_unified(data, "pooled", _Exploding, "c", n_outer=4, store=st)
    assert fits == len(st) and a.equals(b)
    sst = FoldStore(tmp_path / "s")
    c, _ = run_cross_session(data, _Counting, "c", ("T",), ("E",), seeds=(0, 2), store=sst)
    d, _ = run_cross_session(data, _Exploding, "c", ("T",), ("E",), seeds=(0, 2), store=sst)
    assert len(sst) == 8 * 2 and c.equals(d)


# ---------- epoch cache and --prepare-only ----------


def test_prepare_only_fills_the_cache_atomically(tmp_path):
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b", subjects=(1, 2, 3), n_trials=12))
    cache, out = tmp_path / "cache", tmp_path / "prep"
    mod = _script("run_unified")
    assert (
        mod.main(
            [
                "--config",
                "configs/unified/bipolar3_highpass.yaml",
                "--datasets",
                "bci_iv_2b",
                "--prepare-only",
                "--cache-dir",
                str(cache),
                "--out",
                str(out),
            ]
        )
        is None
    )
    assert len(list(cache.glob("bci_iv_2b_*.pkl"))) == 1 and not list(cache.glob("*.tmp"))
    assert not (out / "per_subject.csv").exists()
    run = tmp_path / "run"
    mod.main(
        [
            "--config",
            "configs/unified/bipolar3_highpass.yaml",
            "--datasets",
            "bci_iv_2b",
            "--pipelines",
            "csp_lda",
            "--n-outer",
            "3",
            "--resume",
            "--patience",
            "3",
            "--weight-decay",
            "0.001",
            "--cache-dir",
            str(cache),
            "--out",
            str(run),
        ]
    )
    assert "loaded from cache" in (run / "run.log").read_text()
    assert list((run / "parts").rglob("*_folds/fold*_seed0.csv"))


# ---------- parallel queue ----------


def test_run_queue_prepares_once_runs_in_parallel_then_post(tmp_path):
    rq = _script("run_queue")
    py = sys.executable
    main_q = [
        ("a", f"{py} scripts/run_unified.py --config c.yaml --datasets x --seeds 0 --out o1"),
        ("b", f"{py} scripts/run_unified.py --config c.yaml --datasets x --seeds 1 --out o2"),
        ("c", f"{py} scripts/run_unified.py --config d.yaml --datasets x --out o3"),
    ]
    prep = rq.prepare_commands(main_q, tmp_path)
    assert len(prep) == 2 and all("--prepare-only" in c and "--seeds" not in c for _, c in prep)

    marker = tmp_path / "order.txt"
    main_tsv, post_tsv = tmp_path / "main.tsv", tmp_path / "post.tsv"
    main_tsv.write_text(
        "".join(
            f'm{i}\t{py} -c "import time; time.sleep(0.3); '
            f"open(r'{marker}', 'a').write('m{i}\\\\n')\"\n"
            for i in range(4)
        )
        + f'bad\t{py} -c "raise SystemExit(3)"\n'
    )
    post_tsv.write_text(f"p\t{py} -c \"open(r'{marker}', 'a').write('post\\\\n')\"\n")
    import time

    t = time.time()
    assert (
        rq.main(
            [
                "--jobs",
                "4",
                "--root",
                str(tmp_path / "root"),
                "--main",
                str(main_tsv),
                "--post",
                str(post_tsv),
                "--no-prepare",
            ]
        )
        == 0
    )
    assert time.time() - t < 1.0 + 0.3 * 2  # 4 x 0.3 s ran in parallel
    lines = marker.read_text().split()
    assert lines[-1] == "post" and sorted(lines[:-1]) == ["m0", "m1", "m2", "m3"]
    status = pd.read_csv(tmp_path / "root" / "status.tsv", sep="\t", names=["step", "s", "e", "rc"])
    assert dict(zip(status.step, status.rc))["bad"] == 3 and len(status) == 6
    assert (tmp_path / "root" / "logs" / "m0.log").exists()


def test_run_queue_skips_steps_whose_data_preparation_failed(tmp_path):
    rq = _script("run_queue")
    py = sys.executable
    root = tmp_path / "root"
    # run_unified.py exits with an error for a missing config, so its prepare step fails
    main_tsv = tmp_path / "main.tsv"
    main_tsv.write_text(
        f"bad\t{py} scripts/run_unified.py --config missing.yaml --datasets x --out {tmp_path}/o\n"
        f"ok\t{py} -c \"print('fine')\"\n")
    assert rq.main(["--jobs", "2", "--root", str(root), "--main", str(main_tsv)]) == 0
    status = {line.split("\t")[0]: int(line.split("\t")[3])
              for line in (root / "status.tsv").read_text().splitlines()}
    prep = [k for k in status if k.startswith("prepare_")]
    assert len(prep) == 1 and status[prep[0]] != 0
    assert status["bad"] == rq.SKIPPED and status["ok"] == 0


def test_run_queue_retries_failed_steps_alone_and_kills_hung_ones(tmp_path):
    rq = _script("run_queue")
    py = sys.executable
    root, flag = tmp_path / "root", tmp_path / "flag"
    # "flaky" fails on the first attempt and passes on the retry; "hang" sleeps past the timeout
    main_tsv = tmp_path / "main.tsv"
    main_tsv.write_text(
        f"flaky\t{py} -c \"import os,sys; f=r'{flag}'; e=os.path.exists(f); open(f,'w'); sys.exit(0 if e else 1)\"\n"
        f"hang\t{py} -c \"import time; time.sleep(30)\"\n"
        f"env\t{py} -c \"import os,sys; sys.exit(0 if os.environ['OMP_NUM_THREADS']=='3' else 7)\"\n")
    import time
    t = time.time()
    assert rq.main(["--jobs", "3", "--root", str(root), "--main", str(main_tsv), "--no-prepare",
                    "--retries", "1", "--timeout", str(1 / 60), "--threads", "3"]) == 0
    assert time.time() - t < 10   # the 30 s step was killed (twice: first attempt and retry)
    rows = [line.split("\t") for line in (root / "status.tsv").read_text().splitlines()]
    rc = {r[0]: int(r[3]) for r in rows}
    assert rc["flaky"] == 1 and rc["flaky@retry1"] == 0
    assert rc["hang"] == rq.TIMEOUT and rc["hang@retry1"] == rq.TIMEOUT
    assert rc["env"] == 0 and "env@retry1" not in rc


def test_run_queue_longest_first_from_earlier_timings(tmp_path):
    rq = _script("run_queue")
    prev = tmp_path / "status.tsv"
    prev.write_text("a\t2026-01-01 00:00:00\t2026-01-01 00:01:00\t0\n"
                    "b\t2026-01-01 00:00:00\t2026-01-01 00:09:00\t0\n"
                    "c\t2026-01-01 00:00:00\t2026-01-01 00:50:00\t1\n"     # failed: no timing
                    "c@retry1\t2026-01-01 00:00:00\t2026-01-01 00:05:00\t0\n")
    t = rq.load_timings(str(prev))
    assert t == {"a": 1.0, "b": 9.0, "c": 5.0}
    steps = [("new", "x"), ("a", "x"), ("c", "x"), ("b", "x")]
    assert [n for n, _ in rq.longest_first(steps, t)] == ["b", "c", "a", "new"]
    assert rq.longest_first(steps, {}) == steps
