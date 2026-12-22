"""Class alternation control (docs/paper/HYPOTHESES.md, "Naprzemienność klas w PhysioNet").

    MNE_DATA=~/data/mne python scripts/class_alternation.py --data-dir ~/data/eegmmidb \\
        --out results/class_alternation [--part sequence|prev|split|all]

In PhysioNet runs the class of a trial is the opposite of the previous one in about 75% of the
pairs. A model that recognises the PREVIOUS trial (its trace in the EEG, the gaze left on the side
of the previous target) and inverts it gains accuracy without information on the current trial.

- sequence (A0): P(same class as the previous trial) per subject; a pair is two trials of one run
  with consecutive trial numbers (2a pairs broken by a feet / tongue trial or a rejected trial do
  not count).
- prev (A1): bipolar3, causal 7-30 Hz, 0.5 s windows from -0.5 to 4 s (the data of
  scripts/eeg_time_band.py), current class and previous class decoded on the same trials (the
  second trial of each pair) under the main protocols; above chance of the previous class before
  the cue.
- split (A2): accuracy on alternation vs repeat trials of the PhysioNet results: the main bipolar3
  run of results/paper (5 models, 5 seeds; per-trial rows aligned with the epochs by subject and
  order, checked on the labels) and the "84%" setting (64 channels, 0.5-45 Hz, 0-4 s, N-LNSO; the
  binned-mean LDA of run_hands_feet_control.py, csp_lda_k2, ts_lr, and EEGNet with seeds 0-2 and
  the training of the main runs: the model of the original ~84%). Transition-balanced accuracy =
  mean of the two; inflation = raw - balanced on the same trials.

Writes sequence.csv, prev.csv, prev_summary.csv, split.csv, split_summary.csv, tests.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_tests import _paired_greater  # noqa: E402
from eeg_time_band import DATASETS, PIPES, WINDOWS, evaluate, load, summarize  # noqa: E402
from run_hands_feet_control import BinnedMeanLDA  # noqa: E402
from run_unified import cached_load  # noqa: E402

from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import make_registry  # noqa: E402
from src.eval.stats import above_chance, holm, mean_ci  # noqa: E402

log = logging.getLogger("class_alternation")

MAIN_RUN = "results/paper/within_bipolar3_highpass_physionet"
# the "84%" setting, as in scripts/spatial_patterns.py
WIDE = dict(montage="all", reference="native", eog="none", causal=False, sfreq=160.0,
            band=(0.5, 45.0), tmin=0.0, tmax=4.0, normalization="zscore_subject_channel",
            reject_artifacts=False, keep_boundaries=True)
WIDE_PIPES = {"binned_mean_lda": lambda s: BinnedMeanLDA(seed=s)}
DEEP = ("eegnet", "shallow")
# EEGNet is the model of the original ~84% (README, results/legacy_wideband)
WIDE_PIPELINES = ("binned_mean_lda", "csp_lda_k2", "ts_lr", "eegnet")


def previous(meta: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Class of the previous trial of the same run (-1 without a consecutive predecessor)."""
    m = meta.reset_index(drop=True)
    key = m.subject_uid.astype(str) + "|" + m.session.astype(str) + "|" + m.run.astype(str)
    trial = m.trial.to_numpy(int)
    ok = np.r_[False, (key.values[1:] == key.values[:-1]) & (trial[1:] == trial[:-1] + 1)]
    prev = np.r_[-1, y[:-1]]
    return np.where(ok, prev, -1)


def sequence(a) -> pd.DataFrame:
    rows = []
    for ds in a.datasets:
        d = load(ds, a, band=(7.0, 30.0), tmin=-0.5, tmax=4.0, causal=True)
        prev = previous(d.meta, d.y)
        for s, g in pd.DataFrame(dict(s=d.meta.subject_uid.values, y=d.y, p=prev)).groupby("s"):
            g = g[g.p >= 0]
            rows.append(dict(dataset=ds, subject_uid=s, n_pairs=len(g), p_same=(g.y == g.p).mean()))
        log.info("sequence | %s | P(same) %.3f", ds, pd.DataFrame(rows[-1:]).p_same.mean())
    return pd.DataFrame(rows)


def prev_part(a) -> pd.DataFrame:
    rows = []
    for ds in a.datasets:
        d = load(ds, a, band=(7.0, 30.0), tmin=-0.5, tmax=4.0, causal=True)
        prev = previous(d.meta, d.y)
        keep = prev >= 0
        d = dataclasses.replace(d, X=d.X[keep], y=d.y[keep],
                                meta=d.meta[keep].reset_index(drop=True))
        labels = {"current": d.y, "previous": prev[keep]}
        sf = d.info["sfreq"]
        for t0, t1 in WINDOWS:
            i0, i1 = (int(round((t + 0.5) * sf)) for t in (t0, t1))
            for target, y in labels.items():
                win = dataclasses.replace(d, X=np.ascontiguousarray(d.X[:, :, i0:i1]), y=y)
                for p in a.pipelines:
                    rows.append(evaluate(win, ds, p).assign(dataset=ds, pipeline=p, target=target,
                                                            t0=t0, t1=t1))
            log.info("prev | %s | %.1f-%.1f s | %s", ds, t0, t1,
                     " ".join(f"{r.target.iloc[0][:4]}:{r.pipeline.iloc[0]} "
                              f"{100 * r.acc.mean():.1f}"
                              for r in rows[-2 * len(a.pipelines):]))
    return pd.concat(rows, ignore_index=True)


def split_trials(trials: pd.DataFrame, data, uid_col: str) -> pd.DataFrame:
    """Per-trial rows of one (pipeline, seed) in epoch order per subject -> + transition type."""
    prev = previous(data.meta, data.y)
    ref = pd.DataFrame(dict(uid=data.meta.subject_uid.values, y=data.y, prev=prev))
    out = []
    for uid, g in trials.groupby(uid_col, sort=False):
        r = ref[ref.uid == uid]
        if len(r) != len(g) or not np.array_equal(r.y.values, g.y.values):
            raise ValueError(f"per-trial rows of {uid} do not match the epochs")
        out.append(g.assign(prev=r.prev.values))
    t = pd.concat(out)
    t = t[t.prev >= 0]
    return t.assign(transition=np.where(t.y == t.prev, "repeat", "alternation"))


def per_subject_split(t: pd.DataFrame, uid_col: str, **tags) -> pd.DataFrame:
    acc = t.groupby([uid_col, "seed", "transition"]).correct.mean().unstack()
    raw = t.groupby([uid_col, "seed"]).correct.mean()
    acc = acc.assign(raw=raw).groupby(level=0).mean()   # seeds averaged per subject
    acc["balanced"] = acc[["alternation", "repeat"]].mean(1)
    return acc.rename_axis("subject_uid").reset_index().assign(**tags)


def split_part(a) -> pd.DataFrame:
    rows = []
    run = Path(a.main_run)
    cfg = json.load(open(run / "run_meta.json"))["dataset_cfgs"]["physionet"]
    cfg["data_dir"] = a.data_dir
    data = cached_load("physionet", cfg, Path(a.cache_dir))
    trials = pd.read_csv(run / "per_trial.csv")
    for (p, seed), g in trials.groupby(["pipeline", "seed"], sort=False):
        rows.append(split_trials(g, data, "subject_uid").assign(pipeline=p.split("|")[0],
                                                                setting="bipolar3 7-30 Hz 0.5-4 s"))
    log.info("split | main run aligned (%d pipeline x seed)", len(rows))
    wide = cached_load("physionet", dict(WIDE, data_dir=a.data_dir), Path(a.cache_dir))
    codes, uniq = pd.factorize(wide.meta.subject_uid)
    reg = make_registry(epochs=50, patience=10, weight_decay=1e-4)   # as the main runs
    for p in a.wide_pipelines:
        f = Path(a.out) / f"wide_trials_{p}.csv"   # per-trial predictions, reused on rerun
        if f.exists():
            tr = pd.read_csv(f)
        else:
            make = WIDE_PIPES.get(p) or reg[p]
            seeds = a.deep_seeds if p in DEEP else (0,)
            _, tr = run_nlnso(wide.X, wide.y, codes, make, p, n_outer=5, seeds=seeds)
            tr["subject_uid"] = uniq[tr.subject]
            tr.to_csv(f, index=False)
        for _, g in tr.groupby("seed"):
            rows.append(split_trials(g, wide, "subject_uid").assign(
                pipeline=p, setting="64 ch 0.5-45 Hz 0-4 s"))
        log.info("split | 84%% setting | %s done, acc %.3f", p, tr.correct.mean())
    t = pd.concat(rows, ignore_index=True)
    return pd.concat([per_subject_split(g, "subject_uid", setting=s, pipeline=p)
                      for (s, p), g in t.groupby(["setting", "pipeline"], sort=False)],
                     ignore_index=True)


def tests(prev: pd.DataFrame | None, split: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    if prev is not None:
        pre = prev[(prev.target == "previous") & (prev.t1 <= 0)]
        for (ds, p), g in pre.groupby(["dataset", "pipeline"]):
            r = above_chance(g.acc.values)
            lo, hi = mean_ci(g.acc.values)
            rows.append(dict(hypothesis="A1", dataset=ds, test=f"{p}: previous class, -0.5-0 s",
                             n=len(g), effect=g.acc.mean() - 0.5, ci_lo=lo - 0.5, ci_hi=hi - 0.5,
                             p=r["p"]))
    if split is not None:
        for (s, p), g in split.groupby(["setting", "pipeline"], sort=False):
            g = g.set_index("subject_uid")
            rows.append(_paired_greater("A2", "physionet", g.alternation, g.repeat,
                                        f"{s} | {p}: alternation > repeat"))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = np.nan
    for h, g in t.groupby("hypothesis"):
        ph = holm({i: v for i, v in g.p.items()})
        t.loc[g.index, "p_holm"] = [ph[i] for i in g.index]
    return t


def split_summary(split: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (s, p), g in split.groupby(["setting", "pipeline"], sort=False):
        infl = (g.raw - g.balanced).values
        out.append(dict(setting=s, pipeline=p, n=len(g), raw=g.raw.mean(),
                        alternation=g.alternation.mean(), repeat=g.repeat.mean(),
                        balanced=g.balanced.mean(), inflation=infl.mean(),
                        inflation_ci_lo=mean_ci(infl)[0], inflation_ci_hi=mean_ci(infl)[1]))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="PhysioNet EDF directory")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--pipelines", nargs="+", default=list(PIPES))
    ap.add_argument("--part", choices=["sequence", "prev", "split", "all"], default="all")
    ap.add_argument("--main-run", default=MAIN_RUN)
    ap.add_argument("--wide-pipelines", nargs="+", default=list(WIDE_PIPELINES),
                    help='pipelines of the "84%%" setting')
    ap.add_argument("--deep-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--subjects", nargs="+", type=int, help="limit subjects (smoke test)")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import mne
    mne.set_log_level("ERROR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = ("sequence", "prev", "split") if a.part == "all" else (a.part,)
    if "sequence" in parts:
        seq = sequence(a)
        seq.to_csv(out / "sequence.csv", index=False)
        print(seq.groupby("dataset").agg(n=("p_same", "size"), pairs=("n_pairs", "sum"),
                                         p_same=("p_same", "mean")).round(3))
    if "prev" in parts:
        prev = prev_part(a)
        prev.to_csv(out / "prev.csv", index=False)
        summarize(prev, ["dataset", "target", "pipeline", "t0", "t1"]).to_csv(
            out / "prev_summary.csv", index=False)
    if "split" in parts:
        split = split_part(a)
        split.to_csv(out / "split.csv", index=False)
        s = split_summary(split)
        s.to_csv(out / "split_summary.csv", index=False)
        print(s.round(4).to_string(index=False))
    prev = pd.read_csv(out / "prev.csv") if (out / "prev.csv").exists() else None
    split = pd.read_csv(out / "split.csv") if (out / "split.csv").exists() else None
    t = tests(prev, split)
    t.to_csv(out / "tests.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
