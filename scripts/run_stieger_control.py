"""Stieger2021: horizontal vs vertical target, eye proxies in the cue period (plan S1-S4 in
docs/paper/HYPOTHESES.md, the larger counterpart of H4 / scripts/run_hands_feet_control.py).

    MNE_DATA=~/data/mne python scripts/run_stieger_control.py --out results/stieger2021

Window -2...0 s (target visible, no cursor yet), session 1, cross-subject N-LNSO with 5 outer folds.
Pipelines: ``heog_lda`` (F7 - F8 in 8 bins, shrinkage LDA), ``veog_lda`` (Fp1, Fpz, Fp2 in 8 bins,
``BinnedMeanLDA`` of run_hands_feet_control.py) and ``ts_lr`` on COMMON22 after a 7-30 Hz IIR
band-pass within the epoch. S1: heog_lda left/right > up/down; S2: veog_lda up/down >
left/right (one-sided Wilcoxon per subject, Holm over S1-S2). S3 descriptive. S4: heog_lda in
0.25 s windows.
Writes per_subject.csv, time_course.csv, tests.csv.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_tests import _paired_greater  # noqa: E402
from run_hands_feet_control import BinnedMeanLDA  # noqa: E402

from src.datasets.montage import COMMON22  # noqa: E402
from src.datasets.stieger import load_stieger2021  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import HeogLDA, SklearnPipeline  # noqa: E402
from src.eval.stats import holm, mean_ci  # noqa: E402

log = logging.getLogger("stieger_control")
VEOG = ["Fp1", "Fpz", "Fp2"]
SETS = {"heog_lda": (["F7", "F8"], lambda s: HeogLDA(seed=s)),
        "veog_lda": (VEOG, lambda s: BinnedMeanLDA(seed=s)),
        "ts_lr": (COMMON22, lambda s: SklearnPipeline("ts_lr", s))}


def _pick(data, names):
    ch = list(data.info["channels"])
    return data.X[:, [ch.index(c) for c in names]]


def bandpass(X: np.ndarray, sfreq: float) -> np.ndarray:
    """7-30 Hz IIR (zero-phase) within each epoch: short impulse response, nothing crosses
    trials."""
    import mne
    return mne.filter.filter_data(X.astype(np.float64), sfreq, 7.0, 30.0, method="iir",
                                  verbose=False).astype(np.float32)


def evaluate(data, task: str, sets=SETS, sl=slice(None)) -> pd.DataFrame:
    codes, uniq = pd.factorize(data.meta.subject_uid)
    rows = []
    for name, (names, make) in sets.items():
        X = _pick(data, names)[:, :, sl]
        if name == "ts_lr":
            X = bandpass(X, data.info["sfreq"])
        per, _ = run_nlnso(X, data.y, codes, make, name, n_outer=5)
        rows.append(per.assign(subject_uid=uniq[per.subject], task=task, pipeline=name))
    return pd.concat(rows, ignore_index=True)


def per_task(per: pd.DataFrame, pipe: str, task: str) -> pd.Series:
    g = per[(per.pipeline == pipe) & (per.task == task)]
    return g.set_index("subject_uid").acc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import mne
    mne.set_log_level("ERROR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_stieger2021(a.subjects)
    for t, d in data.items():
        log.info("%s: %d trials, %d subjects", t, len(d.y), d.meta.subject_uid.nunique())
    per = pd.concat([evaluate(d, t) for t, d in data.items()], ignore_index=True)
    per.to_csv(out / "per_subject.csv", index=False)

    sf = data["left_right"].info["sfreq"]
    tc = []
    for t0 in np.arange(-2.0, 0.0, 0.25):
        i0 = int(round((t0 + 2.0) * sf))
        sl = slice(i0, i0 + int(round(0.25 * sf)))
        for t, d in data.items():
            tc.append(evaluate(d, t, {"heog_lda": SETS["heog_lda"]}, sl).assign(t0=t0, t1=t0 + .25))
    tc = pd.concat(tc, ignore_index=True)
    tc.to_csv(out / "time_course.csv", index=False)

    tests = [
        _paired_greater("S1", "stieger2021", per_task(per, "heog_lda", "left_right"),
                        per_task(per, "heog_lda", "up_down"),
                        "Wilcoxon one-sided, heog_lda left_right > up_down"),
        _paired_greater("S2", "stieger2021", per_task(per, "veog_lda", "up_down"),
                        per_task(per, "veog_lda", "left_right"),
                        "Wilcoxon one-sided, veog_lda up_down > left_right"),
    ]
    res = pd.DataFrame(tests)
    ph = holm(dict(zip(res.hypothesis, res.p)))
    res["p_holm"] = res.hypothesis.map(ph)
    res.to_csv(out / "tests.csv", index=False)
    summ = []
    for (t, p), g in per.groupby(["task", "pipeline"]):
        lo, hi = mean_ci(g.acc.values)
        summ.append(dict(task=t, pipeline=p, n=len(g), acc=g.acc.mean(), ci_lo=lo, ci_hi=hi))
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(res.round(4).to_string(index=False))
    print(tc.groupby(["task", "t0"]).acc.mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
