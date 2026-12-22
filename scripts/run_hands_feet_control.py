"""Natural control for the "84% was mostly eyes" claim: horizontal vs vertical cue in PhysioNet.

    python scripts/run_hands_feet_control.py --data-dir ~/documents/datasets/eegmmidb \
        --out results/paper/hands_feet_control

In EEGMMIDB runs 4, 8, 12 the target appears on the LEFT or RIGHT of the screen (left vs right
fist), in runs 6, 10, 14 on the TOP or BOTTOM (both fists vs both feet; PhysioNet dataset page,
doi:10.13026/C28G6P; Schalk et al. 2004, doi:10.1109/TBME.2004.827072). Same subjects, same
hardware, same pipeline. If the frontal-channel accuracy of the left/right task comes from the
horizontal gaze towards the target, a horizontal eye proxy (F7 - F8) should work for left/right and
much less for hands/feet, while the motor-channel classifier (common22, tangent space) works for
both. Cross-subject N-LNSO, binary, chance 50% in both tasks.

Per (task, band, window): ``heog_lda`` (F7 - F8 in 8 time bins, shrinkage LDA), ``frontal_lda``
(Fp1, Fp2, AF7, AF8, F7, F8 in 8 bins) and ``ts_lr`` on the 22 common channels. The window 0.5-4 s
is cut from the 0-4 s epochs after the per-subject z-score (label-free, so statistics differ
negligibly). Writes per_subject.csv, summary.csv, paired.csv, report.md and run_meta.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.contract import UnifiedData  # noqa: E402
from src.datasets.montage import COMMON22  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import HeogLDA, SklearnPipeline  # noqa: E402
from src.eval.provenance import portable_paths, provenance  # noqa: E402
from src.eval.stats import above_chance, mean_ci, paired_wilcoxon, significant  # noqa: E402

log = logging.getLogger("hands_feet_control")

TASKS = {
    "left_right": dict(runs=("R04", "R08", "R12"), classes=("left_hand", "right_hand")),
    "hands_feet": dict(runs=("R06", "R10", "R14"), classes=("both_fists", "feet")),
}
FRONTAL = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8"]


class BinnedMeanLDA:
    """Mean of each channel in ``n_bins`` time bins -> shrinkage LDA (generalizes ``HeogLDA``)."""

    uses_val = False

    def __init__(self, n_bins: int = 8, seed: int = 0):
        self.n_bins = n_bins

    def _feat(self, X):
        bins = np.array_split(X.astype(np.float64), self.n_bins, axis=2)
        return np.concatenate([b.mean(2) for b in bins], 1)

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.clf = lda.fit(self._feat(X_tr), y_tr)
        return self

    @property
    def classes_(self):
        return self.clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba(self._feat(X))


def _pick(X: np.ndarray, channels: list[str], names: list[str]) -> np.ndarray:
    missing = [c for c in names if c not in channels]
    if missing:
        raise KeyError(f"channels missing from the data: {missing}")
    return X[:, [channels.index(c) for c in names]]


def evaluate(data: UnifiedData, task: str, band: str, tmin: float, *, sfreq: float = 160.0,
             n_outer: int = 5, seeds=(0,), split_seed: int = 0,
             pipelines: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Per-subject accuracy of the three pipelines (or ``pipelines``) for one task, band and
    window start; ``split_seed`` draws the N-LNSO folds (scripts/split_sensitivity.py)."""
    ch = list(data.info["channels"])
    start = int(round(tmin * sfreq))
    X = data.X[:, :, start:]
    sets = {"heog_lda": (["F7", "F8"], lambda s: HeogLDA(seed=s)),
            "frontal_lda": (FRONTAL, lambda s: BinnedMeanLDA(seed=s)),
            "ts_lr": (COMMON22, lambda s: SklearnPipeline("ts_lr", s))}
    codes, uniq = pd.factorize(data.meta.subject_uid)
    rows = []
    for name, (names, make) in sets.items():
        if pipelines is not None and name not in pipelines:
            continue
        per, _ = run_nlnso(_pick(X, ch, names), data.y, codes, make, name, n_outer=n_outer,
                           seeds=tuple(seeds), split_seed=split_seed)
        per = per.assign(subject_uid=uniq[per.subject], task=task, band=band, tmin=tmin,
                         pipeline=name)
        rows.append(per)
    return pd.concat(rows, ignore_index=True)


def summarize(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, band, tmin, pipe), g in per.groupby(["task", "band", "tmin", "pipeline"]):
        lo, hi = mean_ci(g.acc.values)
        sig = significant(np.floor(g.n_correct.values + 1e-9).astype(int), g.n_trials.astype(int))
        rows.append(dict(task=task, band=band, tmin=tmin, pipeline=pipe, n_subjects=len(g),
                         acc=g.acc.mean(), ci_lo=lo, ci_hi=hi, frac_significant=float(sig.mean()),
                         p_above_chance=above_chance(g.acc.values)["p"]))
    return pd.DataFrame(rows)


def paired(per: pd.DataFrame) -> pd.DataFrame:
    """left_right minus hands_feet per subject (same subjects, same pipeline, band, window)."""
    rows = []
    for (band, tmin, pipe), g in per.groupby(["band", "tmin", "pipeline"]):
        w = g.pivot_table(index="subject_uid", columns="task", values="acc").dropna()
        if len(w) < 2:
            continue
        t = paired_wilcoxon(w["left_right"], w["hands_feet"])
        rows.append(dict(band=band, tmin=tmin, pipeline=pipe, n_pairs=len(w),
                         mean_diff=t["mean_diff"], ci_lo=t["diff_ci"][0], ci_hi=t["diff_ci"][1],
                         p=t["p"]))
    return pd.DataFrame(rows)


def load_task(task: str, band: str, a) -> UnifiedData:
    from src.datasets import load_dataset
    lo, hi = (float(v) for v in band.split("-"))
    cfg = dict(montage="all", eog="none", band=(lo, hi), tmin=0.0, tmax=4.0, sfreq=160.0,
               normalization="zscore_subject_channel", keep_boundaries=True,
               classes=TASKS[task]["classes"],
               physionet_runs=TASKS[task]["runs"], data_dir=a.data_dir,
               subjects=tuple(a.subjects) if a.subjects else None)
    return load_dataset("physionet", cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True,
                    help="PhysioNet EDF directory with runs 4,6,8,10,12,14")
    ap.add_argument("--bands", nargs="+", default=["0.5-4", "7-30"])
    ap.add_argument("--tmins", nargs="+", type=float, default=[0.0, 0.5])
    ap.add_argument("--subjects", type=int, nargs="+", default=None)
    ap.add_argument("--n-outer", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for band in a.bands:
        data = {t: load_task(t, band, a) for t in TASKS}
        common = set.intersection(*(set(d.meta.subject_uid) for d in data.values()))
        log.info("band %s: %d subjects with both tasks", band, len(common))
        for task, d in data.items():
            keep = d.meta.subject_uid.isin(common).to_numpy()
            d = UnifiedData(d.X[keep], d.y[keep], d.meta[keep].reset_index(drop=True),
                            d.info)
            for tmin in a.tmins:
                parts.append(evaluate(d, task, band, tmin, n_outer=a.n_outer))
                log.info("%s %s tmin=%.1f done", task, band, tmin)
    per = pd.concat(parts, ignore_index=True)
    summ, pair = summarize(per), paired(per)
    per.to_csv(out / "per_subject.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    pair.to_csv(out / "paired.csv", index=False)
    (out / "report.md").write_text(
        "# Hands/feet control (generated by scripts/run_hands_feet_control.py)\n\n"
        "Accuracy %, chance 50%, CI = t interval over subjects.\n\n"
        + summ.round(3).to_markdown(index=False)
        + "\n\nleft_right minus hands_feet, per subject:\n\n"
        + pair.round(4).to_markdown(index=False) + "\n")
    meta = dict(args=vars(a), tasks={k: dict(v) for k, v in TASKS.items()}, provenance=provenance())
    (out / "run_meta.json").write_text(
        json.dumps(portable_paths(json.loads(json.dumps(meta, default=str))), indent=2))
    print(summ.round(3).to_string(index=False))
    print(pair.round(4).to_string(index=False))
    return per, summ, pair


if __name__ == "__main__":
    main()
