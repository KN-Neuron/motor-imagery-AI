"""
Does the EEG model predict the class BEYOND what the eye channels predict? (TODO 5.5)

Trial-level conditional test in the session protocol (2a/2b, real EOG): for every subject, two
logistic regressions on the TEST trials,

    reduced:  y ~ logit(p_eog)
    full:     y ~ logit(p_eog) + logit(p_eeg)

with p_eog the held-out probability of the EOG-only classifier (run_eog_control.py, same
train -> test sessions) and p_eeg the held-out probability of the EEG model (mean over seeds).
The likelihood-ratio statistic 2 * (LL_full - LL_reduced) is chi-square with 1 df under "EEG adds
nothing given EOG" (Wilks 1938, doi:10.1214/aoms/1177732360). Subjects are independent, so the sum
of their statistics is chi-square with df = number of subjects under the global null. The reverse
test (EOG beyond EEG) is reported too: a significant one means the EEG prediction misses the eye
information, a non-significant one with a significant forward test means the EEG model carries the
eye information and more.

Binary tasks only (``p_last`` is the probability of the second class). Descriptive, outside the Holm
family of the confirmatory hypotheses. Both runs need ``session`` and ``trial`` columns in
per_trial.csv (written since the 5.5 change; rerun older runs, ``--resume`` reuses the fits).

    python scripts/eog_residual_test.py --eeg-run results/paper/session_bipolar3_no_eog \\
        --eog-run results/paper/eog_control --out results/paper/eog_residual_no_eog
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KEYS = ["subject_uid", "session", "trial"]
EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _loglik(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Maximum log-likelihood and coefficients of an unpenalized logistic regression (intercept
    included); a column-free X fits the intercept only."""
    if X.shape[1] == 0:
        p = np.full(len(y), y.mean())
        coef = np.array([])
    else:
        from sklearn.linear_model import LogisticRegression

        with warnings.catch_warnings():   # (quasi-)separation: the MLE diverges, LL tends to 0
            warnings.simplefilter("ignore")
            m = LogisticRegression(penalty=None, max_iter=2000).fit(X, y)
        p, coef = m.predict_proba(X)[:, 1], m.coef_[0]
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), coef


def residual_test(paired: pd.DataFrame) -> pd.DataFrame:
    """One row per subject: n, likelihood-ratio statistics and p values in both directions,
    coefficients of the full model, accuracies of both classifiers on the paired trials."""
    rows = []
    for uid, g in paired.groupby("subject_uid", sort=True):
        y = g.y.to_numpy(int)
        if len(np.unique(y)) < 2:
            continue
        e, o = _logit(g.p_eeg), _logit(g.p_eog)
        ll_full, coef = _loglik(np.c_[o, e], y)
        ll_eog, _ = _loglik(o[:, None], y)
        ll_eeg, _ = _loglik(e[:, None], y)
        lr_eeg = max(0.0, 2 * (ll_full - ll_eog))   # EEG beyond EOG
        lr_eog = max(0.0, 2 * (ll_full - ll_eeg))   # EOG beyond EEG
        rows.append(dict(
            subject_uid=uid, dataset=uid.split(":")[0], n=len(y),
            acc_eeg=float(((g.p_eeg > 0.5) == y).mean()),
            acc_eog=float(((g.p_eog > 0.5) == y).mean()),
            coef_eog=float(coef[0]), coef_eeg=float(coef[1]),
            lr_eeg_given_eog=lr_eeg, p_eeg_given_eog=float(stats.chi2.sf(lr_eeg, 1)),
            lr_eog_given_eeg=lr_eog, p_eog_given_eeg=float(stats.chi2.sf(lr_eog, 1)),
            # deviance explained by the EEG term, in bits per trial
            bits_eeg_given_eog=lr_eeg / 2 / np.log(2) / len(y),
        ))
    return pd.DataFrame(rows)


def group_summary(per: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Per dataset and overall: summed chi-square (df = subjects), number of subjects significant
    after Holm across subjects, median coefficient and bits per trial."""
    from src.eval.stats import holm

    out = []
    for name, g in [*per.groupby("dataset"), ("all", per)]:
        row = dict(dataset=name, n_subjects=len(g), n_trials=int(g.n.sum()))
        for d in ("eeg_given_eog", "eog_given_eeg"):
            chi = float(g[f"lr_{d}"].sum())
            row[f"chi2_{d}"] = chi
            row[f"p_{d}"] = float(stats.chi2.sf(chi, len(g)))
            adj = holm(dict(zip(g.subject_uid, g[f"p_{d}"])))
            row[f"n_sig_holm_{d}"] = int(sum(v < alpha for v in adj.values()))
        row["median_coef_eeg"] = float(g.coef_eeg.median())
        row["median_bits_eeg_given_eog"] = float(g.bits_eeg_given_eog.median())
        out.append(row)
    return pd.DataFrame(out)


def pair_trials(eeg: pd.DataFrame, eog: pd.DataFrame, pipeline: str) -> pd.DataFrame:
    for name, df in (("EEG", eeg), ("EOG", eog)):
        missing = {"session", "trial", "subject_uid", "p_last", "y"} - set(df.columns)
        if missing:
            raise SystemExit(f"{name} per_trial.csv lacks {sorted(missing)}: rerun it with the "
                             f"current code (run_unified.py --resume reuses the fitted parts)")
    e = eeg[eeg.pipeline == pipeline]
    if e.empty:
        raise SystemExit(f"no trials of pipeline {pipeline!r} in the EEG run")
    e = (e.assign(session=e.session.astype(str))
         .groupby(KEYS).agg(y=("y", "first"), p_eeg=("p_last", "mean")).reset_index())
    o = (eog.assign(session=eog.session.astype(str))
         .groupby(KEYS).agg(y_eog=("y", "first"), p_eog=("p_last", "mean")).reset_index())
    m = e.merge(o, on=KEYS, how="inner")
    if m.empty:
        raise SystemExit(f"{pipeline}: no trial is in both runs (different subjects or sessions?)")
    if (m.y != m.y_eog).any():
        raise SystemExit(f"{pipeline}: labels differ between the EEG and EOG runs for "
                         f"{int((m.y != m.y_eog).sum())} paired trials (different classes?)")
    if m.y.nunique() > 2 or m.y.max() > 1:
        raise SystemExit(f"{pipeline}: the test is defined for binary tasks only")
    return m.drop(columns="y_eog")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eeg-run", required=True, help="run_unified.py --mode session output")
    ap.add_argument("--eog-run", required=True, help="run_eog_control.py output (same split)")
    ap.add_argument("--pipelines", nargs="+", help="default: every pipeline of the EEG run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    eeg = pd.read_csv(Path(a.eeg_run) / "per_trial.csv")
    eog = pd.read_csv(Path(a.eog_run) / "per_trial.csv")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pers, groups, lines = [], [], ["# EEG beyond EOG: trial-level likelihood-ratio test", "",
                                   f"EEG run: `{a.eeg_run}`, EOG run: `{a.eog_run}`. Descriptive "
                                   "(outside the confirmatory Holm family).", ""]
    for p in a.pipelines or sorted(eeg.pipeline.unique()):
        paired = pair_trials(eeg, eog, p)
        n_eeg = int(eeg[eeg.pipeline == p].groupby(KEYS).ngroups)
        per = residual_test(paired).assign(pipeline=p)
        grp = group_summary(per).assign(pipeline=p)
        pers.append(per), groups.append(grp)
        lines.append(f"## {p}  ({len(paired)} of {n_eeg} EEG test trials paired)")
        lines.append("")
        lines.append(grp.round(4).to_markdown(index=False))
        lines.append("")
    pd.concat(pers, ignore_index=True).to_csv(out / "per_subject.csv", index=False)
    summary = pd.concat(groups, ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


if __name__ == "__main__":
    main()
