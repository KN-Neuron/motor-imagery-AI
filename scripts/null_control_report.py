"""Null control report: runs fitted on permuted training labels (run_unified.py --shuffle-train-labels).

    python scripts/null_control_report.py --root results/paper --out results/paper/null_control

For every ``null_*`` run under ROOT and every (pipeline, dataset): mean accuracy over subjects with a
95% bootstrap CI, the share of subjects above the per-subject binomial threshold (about 5% expected
by chance), and a two-sided Wilcoxon test of the subject accuracies against chance. ``leak`` is True
when the CI lies entirely above chance and the Wilcoxon p < 0.05: the evaluation then lets test
information into training, selection or preprocessing, and every other result of the run is suspect.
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
from src.eval.stats import bootstrap_ci  # noqa: E402


def chance_of(per: pd.DataFrame, run_dir: Path) -> float:
    """1 / number of classes seen in the run's trials (binary runs: 0.5)."""
    tr = run_dir / "per_trial.csv"
    if tr.exists():
        k = pd.read_csv(tr, usecols=["y"]).y.nunique()
        return 1.0 / max(k, 2)
    return 0.5


def report(root: Path) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(p for p in root.glob("null_*") if (p / "per_subject.csv").exists()):
        per = pd.read_csv(run_dir / "per_subject.csv")
        per["pipeline"] = per.pipeline.str.split("|").str[0]
        chance = chance_of(per, run_dir)
        for (pipe, ds), g in per.groupby(["pipeline", "dataset"]):
            acc = g.acc.to_numpy(float)
            lo, hi = bootstrap_ci(acc)
            n_corr = np.round(g.n_correct.to_numpy(float)).astype(int)
            sig = [binomtest(int(c), int(n), chance, alternative="greater").pvalue < 0.05
                   for c, n in zip(n_corr, g.n_trials)]
            d = acc - chance
            p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
            rows.append(dict(run=run_dir.name, pipeline=pipe, dataset=ds, n_subjects=len(g),
                             chance=chance, mean_acc=acc.mean(), ci_lo=lo, ci_hi=hi,
                             share_subjects_above_chance_p05=float(np.mean(sig)),
                             wilcoxon_p_two_sided=p,
                             leak=bool(lo > chance and p < 0.05)))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = report(Path(a.root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "null_control.csv", index=False)
    if df.empty:
        print("no null_* runs with per_subject.csv under", a.root)
        return 1
    print(df.round(3).to_string(index=False))
    bad = df[df.leak]
    msg = ("LEAK SUSPECTED in: " + ", ".join(f"{r.run}/{r.pipeline}/{r.dataset}" for r in bad.itertuples())
           if len(bad) else "no leak: every null accuracy is compatible with chance")
    print(msg)
    (out / "verdict.txt").write_text(msg + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
