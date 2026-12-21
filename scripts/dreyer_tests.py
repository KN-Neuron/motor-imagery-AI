"""Dreyer2023 extension: tests D1-D4 of docs/paper/HYPOTHESES.md (planned before reading data).

    python scripts/dreyer_tests.py --root results/dreyer2023 --out results/dreyer2023/tests

Reads (all within subject, runs 1-2 -> runs 3-6, scripts/run_dreyer2023.sh):
eog_central (EOG-only, 0-1.25 s), eog_feedback (EOG-only, 1.25-4 s), session_no_eog and
session_regression_eog (EEG, run_unified.py --mode session). Four one-sided tests, Holm over the
family; descriptive: TOST +-2 pp for D4 and the same EEG comparison for the other models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.confirmatory_tests import _paired_greater, per_subject  # noqa: E402
from src.eval.stats import holm, mean_ci, tost_paired  # noqa: E402

DS = "dreyer2023"
PRIMARY = "eegnet"
MARGIN = 0.02


def _load(root: Path, run: str, pipeline: str | None = None) -> pd.Series:
    try:
        return per_subject(root / run, pipeline, DS)
    except FileNotFoundError:
        return pd.Series(dtype=float)


def run(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    central, feedback = _load(root, "eog_central"), _load(root, "eog_feedback")
    none = _load(root, "session_no_eog", PRIMARY)
    reg = _load(root, "session_regression_eog", PRIMARY)
    half = lambda s: pd.Series(0.5, index=s.index)  # noqa: E731
    res = pd.DataFrame([
        _paired_greater("D1", DS, central, half(central),
                        "Wilcoxon one-sided, EOG-only 0-1.25 s > 0.5"),
        _paired_greater("D2", DS, feedback, half(feedback),
                        "Wilcoxon one-sided, EOG-only 1.25-4 s > 0.5"),
        _paired_greater("D3", DS, feedback, central,
                        "Wilcoxon one-sided, EOG-only 1.25-4 s > 0-1.25 s"),
        _paired_greater("D4", DS, none, reg, f"Wilcoxon one-sided, {PRIMARY} none > regression"),
    ])
    ok = res.status == "ok"
    adj = holm({str(i): p for i, p in res.loc[ok, "p"].items()})
    res["p_holm"] = [adj.get(str(i), np.nan) for i in res.index]
    res["significant"] = res.p_holm < 0.05

    rows = []      # descriptive: every model, regression vs none, with TOST
    for proto in ("session", "within"):
        a_dir, b_dir = root / f"{proto}_regression_eog", root / f"{proto}_no_eog"
        if not (a_dir / "per_subject.csv").exists() or not (b_dir / "per_subject.csv").exists():
            continue
        models = pd.read_csv(b_dir / "per_subject.csv").pipeline.str.split("|").str[0].unique()
        for m in models:
            a, b = per_subject(a_dir, m, DS).align(per_subject(b_dir, m, DS), join="inner")
            d = a - b
            t = tost_paired(a, b, MARGIN)
            lo, hi = mean_ci(d)
            rows.append(dict(protocol=proto, model=m, n=len(d), acc_none=b.mean(), acc_reg=a.mean(),
                             diff=d.mean(), ci_lo=lo, ci_hi=hi, tost_p=t["p"], bound=t["bound"]))
    return res, pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, desc = run(Path(a.root))
    res.to_csv(out / "tests.csv", index=False)
    desc.to_csv(out / "regression_vs_none.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.drop(columns="test").to_string(index=False))
    print(desc.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
