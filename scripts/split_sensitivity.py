"""Sensitivity of the cross-subject results to the N-LNSO fold assignment (TODO 5.11).

    MNE_DATA=~/data/mne python scripts/split_sensitivity.py --data-dir ~/data/eegmmidb \\
        --out results/split_sensitivity [--split-seeds 0 1 ... 9]

N-LNSO assigns subjects to the 5 outer folds with one seed (``split_seed=0`` in every run). Here the
assignment is redrawn with split seeds 0-9 (training seed 0), PhysioNet only (2a, 2b and Dreyer2023
use session splits or LOSO, nothing random):

- main: bipolar3 7-30 Hz, 0.5-4 s (dataset config of
  results/paper/within_bipolar3_highpass_physionet) with csp_lda_k2, ts_lr, eegnet; eegnet also
  with the 0-4 s window (window0_within_physionet).
- wide: the "84%" setting (64 channels, 0.5-45 Hz, 0-4 s; scripts/class_alternation.py) with the
  binned-mean LDA and ts_lr.
- h4: heog_lda left/right vs hands/feet, 0.5-4 Hz, 0-4 s (scripts/run_hands_feet_control.py).

Per split seed: H3 (scripts/confirmatory_tests.h3_test; the 2a/2b drops from results/paper, LOSO)
and H4 (_paired_greater). Each (part, pipeline, split seed) is saved under parts/ and reused on a
rerun. Writes per_subject.csv, group.csv (mean per split seed), spread.csv, tests.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from class_alternation import WIDE, WIDE_PIPES  # noqa: E402
from confirmatory_tests import BNCI, PRIMARY, _paired_greater, h3_test, per_subject  # noqa: E402
from run_hands_feet_control import TASKS, load_task  # noqa: E402
from run_hands_feet_control import evaluate as hf_evaluate  # noqa: E402
from run_unified import cached_load  # noqa: E402

from src.datasets.contract import UnifiedData  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import make_registry  # noqa: E402
from src.eval.stats import mean_ci  # noqa: E402

log = logging.getLogger("split_sensitivity")

PAPER = Path("results/paper")
MAIN = {"main 0.5-4 s": "within_bipolar3_highpass_physionet",
        "main 0-4 s": "window0_within_physionet"}
PIPES = {"main 0.5-4 s": ("csp_lda_k2", "ts_lr", "eegnet"), "main 0-4 s": ("eegnet",),
         "wide": ("binned_mean_lda", "ts_lr")}


def cached_part(out: Path, tag: str, fn) -> pd.DataFrame:
    f = out / "parts" / f"{tag}.csv"
    if f.exists():
        return pd.read_csv(f)
    df = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def nlnso_part(a, setting: str, data) -> list[pd.DataFrame]:
    reg = make_registry(epochs=50, patience=10, weight_decay=1e-4)   # as the main runs
    codes, uniq = pd.factorize(data.meta.subject_uid)
    rows = []
    for p in PIPES[setting]:
        make = WIDE_PIPES.get(p) or reg[p]
        for s in a.split_seeds:
            def fn(make=make, p=p, s=s):
                per, _ = run_nlnso(data.X, data.y, codes, make, p, n_outer=5, seeds=(0,),
                                   split_seed=s)
                return pd.DataFrame(dict(subject_uid=uniq[per.subject], acc=per.acc.values))
            df = cached_part(Path(a.out), f"{setting.replace(' ', '_')}_{p}_split{s}", fn)
            rows.append(df.assign(setting=setting, pipeline=p, split_seed=s))
            log.info("%s | %s | split %d | %.1f", setting, p, s, 100 * df.acc.mean())
    return rows


def h4_part(a) -> list[pd.DataFrame]:
    data = {t: load_task(t, "0.5-4", a) for t in TASKS}
    common = set.intersection(*(set(d.meta.subject_uid) for d in data.values()))
    rows = []
    for task, d in data.items():
        keep = d.meta.subject_uid.isin(common).to_numpy()
        d = UnifiedData(d.X[keep], d.y[keep], d.meta[keep].reset_index(drop=True), d.info)
        for s in a.split_seeds:
            def fn(d=d, task=task, s=s):
                per = hf_evaluate(d, task, "0.5-4", 0.0, split_seed=s, pipelines=("heog_lda",))
                return per[["subject_uid", "acc"]]
            df = cached_part(Path(a.out), f"h4_{task}_split{s}", fn)
            rows.append(df.assign(setting=f"h4 {task}", pipeline="heog_lda", split_seed=s))
            log.info("h4 | %s | split %d | %.1f", task, s, 100 * df.acc.mean())
    return rows


def tests(per: pd.DataFrame) -> pd.DataFrame:
    bnci = pd.concat([per_subject(PAPER / "window0_within_bnci", PRIMARY, ds)
                      - per_subject(PAPER / "within_bipolar3_highpass_bnci", PRIMARY, ds)
                      for ds in BNCI])
    rows = []
    for s, g in per.groupby("split_seed"):
        acc = {k: v.set_index("subject_uid").acc for k, v in g.groupby(["setting", "pipeline"])}
        if ("main 0-4 s", PRIMARY) in acc and ("main 0.5-4 s", PRIMARY) in acc:
            phy = acc[("main 0-4 s", PRIMARY)] - acc[("main 0.5-4 s", PRIMARY)]
            rows.append(dict(h3_test(phy, bnci), split_seed=s))
        if ("h4 left_right", "heog_lda") in acc:
            lr, hf = acc[("h4 left_right", "heog_lda")], acc[("h4 hands_feet", "heog_lda")]
            test = "Wilcoxon one-sided, heog_lda left_right > hands_feet"
            rows.append(dict(_paired_greater("H4", "physionet", lr, hf, test), split_seed=s))
    return pd.DataFrame(rows)


def spread(per: pd.DataFrame, group: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (st, p), g in group.groupby(["setting", "pipeline"], sort=False):
        sp = per[(per.setting == st) & (per.pipeline == p)]
        lo, hi = mean_ci(sp[sp.split_seed == g.split_seed.min()].acc.values)
        sd_subj = sp.groupby("subject_uid").acc.std()
        out.append(dict(setting=st, pipeline=p, n_splits=len(g), mean=g.acc.mean(),
                        min=g.acc.min(), max=g.acc.max(),
                        range_pp=100 * (g.acc.max() - g.acc.min()),
                        sd_pp=100 * g.acc.std(), ci_halfwidth_pp=100 * (hi - lo) / 2,
                        subject_sd_pp_median=100 * sd_subj.median()))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="PhysioNet EDF directory")
    ap.add_argument("--split-seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--parts", nargs="+", default=["main", "wide", "h4"])
    ap.add_argument("--subjects", nargs="+", type=int, help="limit subjects (smoke test)")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import mne
    mne.set_log_level("ERROR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub = dict(subjects=tuple(a.subjects)) if a.subjects else {}
    rows = []
    if "wide" in a.parts:
        data = cached_load("physionet", dict(WIDE, data_dir=a.data_dir, **sub), Path(a.cache_dir))
        rows += nlnso_part(a, "wide", data)
    if "h4" in a.parts:
        rows += h4_part(a)
    if "main" in a.parts:
        for setting, run in MAIN.items():
            cfg = json.load(open(PAPER / run / "run_meta.json"))["dataset_cfgs"]["physionet"]
            data = cached_load("physionet", dict(cfg, data_dir=a.data_dir, **sub),
                               Path(a.cache_dir))
            rows += nlnso_part(a, setting, data)
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(out / "per_subject.csv", index=False)
    group = per.groupby(["setting", "pipeline", "split_seed"], sort=False).acc.mean().reset_index()
    group.to_csv(out / "group.csv", index=False)
    sp = spread(per, group)
    sp.to_csv(out / "spread.csv", index=False)
    t = tests(per)
    t.to_csv(out / "tests.csv", index=False)
    print(sp.round(2).to_string(index=False))
    if len(t):
        print(t[["hypothesis", "split_seed", "effect", "p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
