"""Null control report: runs fitted on permuted training labels
(run_unified.py --shuffle-train-labels).

    python scripts/null_control_report.py --root results/paper --out results/paper/null_control

For every ``null_*`` run under ROOT and every (pipeline, dataset):

* ``chance_majority``: per subject, the share of the most frequent class in its test trials,
  averaged over subjects. A model fitted on permuted labels still learns the class proportions,
  so this, not 1/K, is what it reaches without any leak (PhysioNet test sets are slightly
  unbalanced).
* ``excess``: mean over subjects of accuracy minus that subject's majority share, with a 95%
  CI (src.eval.stats.mean_ci), and the two-sided Wilcoxon p of the subject excesses; ``p_holm``
  corrects it over all cells of the report.
* ``seed_excess_min/max`` and ``seeds_positive``: the excess per seed. One permutation is shared by
  all folds of a seed, so a permutation that happens to keep part of the true labels lifts every
  subject of that seed at once; subjects are then not independent and the subject test alone is
  too liberal. A real leak shows in every seed.
* ``leak`` = p_holm < 0.05 and CI of the excess above 0 and the excess positive in every seed. When
  True, the evaluation lets test information into training, selection or preprocessing, and every
  other result of the run is suspect.
* For reference, the criterion fixed before the run (chance 1/K, uncorrected): ``p_vs_nominal`` and
  ``leak_nominal``.

Descriptive control, not in the confirmatory family (docs/paper/HYPOTHESES.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import holm, mean_ci  # noqa: E402


def _wilcoxon(d: np.ndarray) -> float:
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan


def cell_stats(t: pd.DataFrame) -> dict:
    """Statistics of one (run, pipeline, dataset) from its test trials (columns subject, seed, y,
    correct)."""
    nominal = 1.0 / max(t.y.nunique(), 2)
    by = t.groupby(["subject", "seed"])
    ss = pd.DataFrame(dict(acc=by.correct.mean(), n=by.size(),
                           maj=by.y.agg(lambda s: s.value_counts(normalize=True).max())))
    subj = ss.groupby(level="subject").mean()
    excess = (subj.acc - subj.maj).to_numpy()
    lo, hi = mean_ci(excess)
    seed = ss.groupby(level="seed").mean()
    seed_ex = (seed.acc - seed.maj).to_numpy()
    sig = [binomtest(int(round(r.acc * r.n)), int(round(r.n)), min(r.maj, 1 - 1e-9),
                     alternative="greater").pvalue < 0.05 for r in subj.itertuples()]
    return dict(n_subjects=len(subj), n_seeds=len(seed), chance_nominal=nominal,
                chance_majority=float(subj.maj.mean()), mean_acc=float(subj.acc.mean()),
                excess=float(excess.mean()), excess_ci_lo=lo, excess_ci_hi=hi,
                seed_excess_min=float(seed_ex.min()), seed_excess_max=float(seed_ex.max()),
                seeds_positive=int((seed_ex > 0).sum()),
                share_subjects_above_chance_p05=float(np.mean(sig)),
                p_wilcoxon=_wilcoxon(excess),
                p_vs_nominal=_wilcoxon(subj.acc.to_numpy() - nominal),
                ci_lo_acc=mean_ci(subj.acc.to_numpy())[0])


def report(root: Path) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(p for p in root.glob("null_*") if (p / "per_trial.csv").exists()):
        t = pd.read_csv(run_dir / "per_trial.csv")
        if "dataset" not in t:
            t["dataset"] = t.pipeline.astype(str).str.split("|").str[-1]
        t["pipe"] = t.pipeline.astype(str).str.split("|").str[0]
        if "seed" not in t:
            t["seed"] = 0
        for (pipe, ds), g in t.groupby(["pipe", "dataset"]):
            rows.append(dict(run=run_dir.name, pipeline=pipe, dataset=ds, **cell_stats(g)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = pd.Series(holm(df.p_wilcoxon.dropna().to_dict()), dtype=float).reindex(df.index)
    df["leak"] = (df.p_holm < 0.05) & (df.excess_ci_lo > 0) & (df.seeds_positive == df.n_seeds)
    df["leak_nominal"] = (df.ci_lo_acc > df.chance_nominal) & (df.p_vs_nominal < 0.05)
    return df.drop(columns="ci_lo_acc")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = report(Path(a.root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "null_control.csv", index=False)
    if df.empty:
        print("no null_* runs with per_trial.csv under", a.root)
        return 1
    print(df.round(3).to_string(index=False))
    name = lambda r: f"{r.run}/{r.pipeline}/{r.dataset}"  # noqa: E731
    bad = df[df.leak]
    msg = ("LEAK SUSPECTED in: " + ", ".join(map(name, bad.itertuples())) if len(bad)
           else "no leak: every null accuracy is compatible with chance "
                "(majority class, Holm, every seed)")
    nom = df[df.leak_nominal & ~df.leak]
    if len(nom):
        msg += ("\nflagged only by the pre-run criterion (chance 1/K, uncorrected): "
                + ", ".join(map(name, nom.itertuples())))
    print(msg)
    (out / "verdict.txt").write_text(msg + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
