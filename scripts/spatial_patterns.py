"""Where on the head do the decoders look? Spatial patterns of linear models (TODO 5.3).

    MNE_DATA=~/data/mne python scripts/spatial_patterns.py --data-dir ~/data/eegmmidb \\
        --out results/spatial_patterns

Weights of a linear decoder are not interpretable (they also cancel noise); the activation pattern
A = Cov(features) w is (Haufe et al. 2014, NeuroImage 87:96-110,
doi:10.1016/j.neuroimage.2013.10.067).
Per subject, all trials, every EEG channel of the dataset (montage ``all``), two linear models:

- ``mean``: mean amplitude of each channel in 8 time bins, shrinkage LDA (the ``frontal_lda`` /
  ``heog_lda`` features of run_hands_feet_control.py on all channels): slow potentials and eye
  movements. Pattern = Cov(F) w, channel weight = mean |A| over bins.
- ``csp``: CSP (pyriemann, on Ledoit-Wolf trial covariances) with log-variance and shrinkage
  LDA; patterns of the two filters that separate the classes most (Blankertz et al. 2008,
  doi:10.1109/MSP.2008.4408441); channel weight = mean |pattern| of the two.

Each subject's channel weights are scaled to sum to 1, so subjects count equally. Frontal share =
mean weight on the most anterior channels the dataset has (PhysioNet Fp1, Fp2, AF7, AF8, F7, F8;
2a Fz; Dreyer2023 F3, Fz, F4) / (that + mean weight on C3, C1, Cz, C2, C4). Cross-validated accuracy
(5-fold within subject) is reported next to it. Conditions differ in band, window and ocular removal
(see CONDITIONS); paired Wilcoxon of the frontal share between conditions of one dataset.
Pooled: the same two models fitted on all subjects at once (the cross-subject setting of the
"84%" result; data are z-scored per subject), accuracy per subject by 5-fold subject-grouped CV
(paired Wilcoxon between conditions, e.g. without vs with ICA), frontal share with a 95% bootstrap
interval over subjects (200 resamples of subjects, model refitted).
Descriptive, outside the Holm family. Writes patterns.csv (per-subject mean and pooled weight per
channel), per_subject.csv, summary.csv, pooled.csv, pooled_per_subject.csv, tests.csv.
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
from run_unified import cached_load  # noqa: E402

from src.datasets.contract import PROXY_CHANNELS  # noqa: E402
from src.datasets.dreyer import DREYER_FLAGGED, N_SUBJECTS  # noqa: E402
from src.eval.stats import mean_ci, paired_wilcoxon  # noqa: E402

log = logging.getLogger("spatial_patterns")

FRONTAL = {"physionet": list(PROXY_CHANNELS), "bci_iv_2a": ["Fz"], "dreyer2023": ["F3", "Fz", "F4"]}
MOTOR = ["C3", "C1", "Cz", "C2", "C4"]
BASE = dict(montage="all", reference="native", eog="none", causal=False, sfreq=160.0, tmax=4.0,
            normalization="zscore_subject_channel", reject_artifacts=False, keep_boundaries=True)
# (dataset, condition) -> overrides of BASE; "wide 0-4 s" on PhysioNet is the "84%" setting
# (64 channels, 0.5-45 Hz, window from the cue)
CONDITIONS = {
    ("physionet", "0.5-45 Hz, 0-4 s"): dict(band=(0.5, 45.0), tmin=0.0),
    ("physionet", "0.5-45 Hz, 0.5-4 s"): dict(band=(0.5, 45.0), tmin=0.5),
    ("physionet", "7-30 Hz, 0.5-4 s"): dict(band=(7.0, 30.0), tmin=0.5),
    ("bci_iv_2a", "0.5-45 Hz, 0.5-4 s"): dict(band=(0.5, 45.0), tmin=0.5),
    ("bci_iv_2a", "7-30 Hz, 0.5-4 s"): dict(band=(7.0, 30.0), tmin=0.5),
    ("bci_iv_2a", "0.5-45 Hz, 0.5-4 s, EOG regression"): dict(band=(0.5, 45.0), tmin=0.5,
                                                             eog="regression_eog"),
    ("dreyer2023", "0.5-45 Hz, 0.5-4 s"): dict(band=(0.5, 45.0), tmin=0.5),
    ("dreyer2023", "7-30 Hz, 0.5-4 s"): dict(band=(7.0, 30.0), tmin=0.5),
    ("dreyer2023", "0.5-45 Hz, 0.5-4 s, ICA"): dict(band=(0.5, 45.0), tmin=0.5, eog="ica_eog",
                                                    eog_derivation="bipolar"),
}
SUBJECTS = {"dreyer2023": tuple(s for s in range(1, N_SUBJECTS + 1) if s not in DREYER_FLAGGED)}
N_BINS = 8


def binned_mean(X: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """(trials, channels, times) -> (trials, channels * bins), channel-major."""
    return np.stack([b.mean(2) for b in np.array_split(X.astype(np.float64), n_bins, axis=2)],
                    axis=2).reshape(len(X), -1)


def features(X: np.ndarray) -> dict[str, np.ndarray]:
    """Computed once per condition, so refits (CV, bootstrap) never copy the epochs: binned means
    and Ledoit-Wolf covariance of every trial (pyriemann, as in the ts_lr pipeline)."""
    from pyriemann.estimation import Covariances
    return {"mean": binned_mean(X), "csp": Covariances("lwf").fit_transform(X.astype(np.float64))}


def lda():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def model(name: str):
    from pyriemann.spatialfilters import CSP
    from sklearn.pipeline import make_pipeline
    return lda() if name == "mean" else make_pipeline(CSP(nfilter=4, log=True), lda())


def pattern(name: str, F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Channel weights (channels,) of model ``name`` fitted on features F.

    mean: Haufe pattern Cov(F) w of shrinkage LDA, mean |A| over time bins.
    csp: mean |pattern| of the two most discriminative CSP filters (pyriemann CSP sorts them first
    for two classes; patterns = pinv(filters).T)."""
    from pyriemann.spatialfilters import CSP
    if name == "mean":
        w = lda().fit(F, y).coef_[0]
        A = np.cov(F, rowvar=False) @ w
        return np.abs(A.reshape(-1, N_BINS)).mean(1)
    p = CSP(nfilter=2, log=True).fit(F, y).patterns_
    return np.abs(p).mean(0)


def cv_accuracy(name: str, F, y, seed: int = 0) -> float:
    """Within-subject 5-fold accuracy."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(model(name), F, y, cv=cv).mean())


def frontal_share(weights: pd.Series, dataset: str) -> float:
    f = weights[[c for c in FRONTAL[dataset] if c in weights.index]].mean()
    m = weights[MOTOR].mean()
    return float(f / (f + m))


def _weights(name, F, y, ch):
    w = pd.Series(pattern(name, F, y), index=ch)
    return w / w.sum()


def analyse(data, feats, dataset: str, condition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ch = list(data.info["channels"])
    per, pats = [], []
    for uid in sorted(data.meta.subject_uid.unique()):
        idx = np.flatnonzero(data.meta.subject_uid.values == uid)
        y = data.y[idx]
        if min(np.bincount(y, minlength=2)) < 5:
            continue
        for name in ("mean", "csp"):
            w = _weights(name, feats[name][idx], y, ch)
            per.append(dict(dataset=dataset, condition=condition, model=name, subject_uid=uid,
                            n_trials=len(y), acc=cv_accuracy(name, feats[name][idx], y),
                            frontal_share=frontal_share(w, dataset)))
            pats.append(w.rename(uid).to_frame().T.assign(model=name))
    P = pd.concat(pats)
    patterns = (P.groupby("model").mean().reset_index()
                .melt(id_vars="model", var_name="channel", value_name="weight")
                .assign(dataset=dataset, condition=condition))
    return pd.DataFrame(per), patterns


def _boot_share(name, F, y, idx, ch, dataset):
    return frontal_share(_weights(name, F[idx], y[idx], ch), dataset)


def pooled(data, feats, dataset: str, condition: str, n_boot: int = 200, seed: int = 0,
           n_jobs: int = 1):
    """Patterns of the models fitted on all subjects; bootstrap over subjects for the share."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold, cross_val_predict
    ch = list(data.info["channels"])
    y = data.y
    accs = []
    groups = pd.factorize(data.meta.subject_uid)[0]
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows, pats = [], []
    for name in ("mean", "csp"):
        F = feats[name]
        w = _weights(name, F, y, ch)
        draws = [np.concatenate([np.flatnonzero(groups == g)
                                 for g in rng.choice(uniq, len(uniq), replace=True)])
                 for _ in range(n_boot)]
        boot = Parallel(n_jobs=n_jobs)(delayed(_boot_share)(name, F, y, idx, ch, dataset)
                                       for idx in draws)
        pred = cross_val_predict(model(name), F, y, groups=groups,
                                 cv=GroupKFold(min(5, len(uniq))), n_jobs=n_jobs)
        subj = pd.Series(pred == y).groupby(data.meta.subject_uid.values).mean()
        accs.append(pd.DataFrame(dict(dataset=dataset, condition=condition, model=name,
                                      subject_uid=subj.index, acc=subj.values)))
        rows.append(dict(dataset=dataset, condition=condition, model=name, n=len(uniq),
                         acc=float(subj.mean()),
                         frontal_share=frontal_share(w, dataset),
                         ci_lo=float(np.percentile(boot, 2.5)),
                         ci_hi=float(np.percentile(boot, 97.5))))
        pats.append(pd.DataFrame(dict(model=name, channel=ch, weight=w.values,
                                      dataset=dataset, condition=condition, fit="pooled")))
    return pd.DataFrame(rows), pd.concat(pats), pd.concat(accs)


def tests(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, model), g in per.groupby(["dataset", "model"]):
        w = g.pivot_table(index="subject_uid", columns="condition", values="frontal_share")
        conds = [c for (d, c) in CONDITIONS if d == ds]
        for a, b in zip(conds[1:], [conds[0]] * (len(conds) - 1)):
            if a not in w or b not in w:
                continue
            ab = w[[a, b]].dropna()
            t = paired_wilcoxon(ab[b], ab[a])
            rows.append(dict(dataset=ds, model=model, a=b, b=a, n=len(ab),
                             share_a=ab[b].mean(), share_b=ab[a].mean(),
                             diff=t["mean_diff"], ci_lo=t["diff_ci"][0], ci_hi=t["diff_ci"][1],
                             p=t["p"]))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="PhysioNet EDF directory")
    ap.add_argument("--datasets", nargs="+", default=["physionet", "bci_iv_2a", "dreyer2023"])
    ap.add_argument("--subjects", nargs="+", type=int, help="limit subjects (smoke test)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8, help="parallel bootstrap fits")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import mne
    mne.set_log_level("ERROR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pers, pats, pools, paccs = [], [], [], []
    for (ds, cond), over in CONDITIONS.items():
        if ds not in a.datasets:
            continue
        cfg = dict(BASE, **over)
        subj = tuple(a.subjects) if a.subjects else SUBJECTS.get(ds)
        if subj:
            cfg["subjects"] = subj
        if ds == "physionet":
            cfg["data_dir"] = a.data_dir
        data = cached_load(ds, cfg, Path(a.cache_dir))
        feats = features(data.X)
        per, pat = analyse(data, feats, ds, cond)
        log.info("%s | %s: %d subjects, frontal share mean %.2f (mean), %.2f (csp)", ds, cond,
                 per.subject_uid.nunique(), per[per.model == "mean"].frontal_share.mean(),
                 per[per.model == "csp"].frontal_share.mean())
        pool, ppat, pacc = pooled(data, feats, ds, cond, n_boot=a.n_boot, n_jobs=a.jobs)
        log.info("   pooled: frontal share %.2f (mean), %.2f (csp), acc %.3f / %.3f",
                 *pool.frontal_share, *pool.acc)
        pers.append(per)
        pats += [pat.assign(fit="per_subject"), ppat]
        pools.append(pool)
        paccs.append(pacc)
    per, pat = pd.concat(pers, ignore_index=True), pd.concat(pats, ignore_index=True)
    per.to_csv(out / "per_subject.csv", index=False)
    pat.to_csv(out / "patterns.csv", index=False)
    summ = []
    for (ds, cond, model), g in per.groupby(["dataset", "condition", "model"], sort=False):
        lo, hi = mean_ci(g.frontal_share.values)
        summ.append(dict(dataset=ds, condition=cond, model=model, n=len(g), acc=g.acc.mean(),
                         frontal_share=g.frontal_share.mean(), ci_lo=lo, ci_hi=hi))
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    pool = pd.concat(pools, ignore_index=True)
    pool.to_csv(out / "pooled.csv", index=False)
    print(pool.round(3).to_string(index=False))
    pacc = pd.concat(paccs, ignore_index=True)
    pacc.to_csv(out / "pooled_per_subject.csv", index=False)
    t = pd.concat([tests(per).assign(fit="per_subject", measure="frontal_share"),
                   tests(pacc.rename(columns={"acc": "frontal_share"}))
                   .rename(columns={"share_a": "acc_a", "share_b": "acc_b"})
                   .assign(fit="pooled", measure="acc")], ignore_index=True)
    t.to_csv(out / "tests.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
