"""The four confirmatory hypotheses of the paper (docs/paper/HYPOTHESES.md), Holm over the family.

    python scripts/confirmatory_tests.py --root results/paper --out results/paper/confirmatory

Reads the run outputs of scripts/run_paper_night.sh (phases session, within, eog, window,
handsfeet) and runs exactly one pre-specified test per (hypothesis, dataset): six tests in all,
Holm-adjusted together. Everything else in the paper is descriptive. A missing run gives a row
with status "missing" and is left out of the Holm family (reported, not silently dropped).
Writes confirmatory.csv and report.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import holm, mean_ci, rank_biserial_paired  # noqa: E402

PRIMARY = "eegnet"   # primary model of H2 and H3, fixed before the runs
BNCI = ("bci_iv_2a", "bci_iv_2b")


def per_subject(path: Path, pipeline: str | None = None, dataset: str | None = None,
                **eq) -> pd.Series:
    """Accuracy per subject_uid from one per_subject.csv, filtered by pipeline/dataset/columns."""
    per = pd.read_csv(path / "per_subject.csv")
    if "subject_uid" not in per:
        per["subject_uid"] = per["subject"].astype(str)
    if pipeline is not None:
        per = per[per["pipeline"].astype(str).str.split("|").str[0] == pipeline]
    if dataset is not None:
        per = per[per["dataset"] == dataset]
    for col, val in eq.items():
        per = per[np.isclose(per[col], val)] if isinstance(val, float) else per[per[col] == val]
    return per.groupby("subject_uid")["acc"].mean()


def _row(h, dataset, test, n, effect, ci, r, p, status="ok"):
    return dict(hypothesis=h, dataset=dataset, test=test, n=n, effect=effect, ci_lo=ci[0],
                ci_hi=ci[1], rank_biserial=r, p=p, status=status)


def _paired_greater(h, ds, a: pd.Series, b: pd.Series, test: str):
    """One-sided paired Wilcoxon a > b on the subjects present in both."""
    a, b = a.align(b, join="inner")
    if len(a) < 2:
        return _row(h, ds, test, len(a), np.nan, (np.nan, np.nan), np.nan, np.nan, "missing")
    d = (a - b).to_numpy()
    p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, alternative="greater").pvalue)
    return _row(h, ds, test, len(d), float(d.mean()), mean_ci(d), rank_biserial_paired(a, b), p)


def h1_eog_only(root: Path) -> list[dict]:
    """H1: EOG-only classifier above chance (cross-subject LOSO, 0.5-30 Hz), 2a and 2b."""
    rows = []
    for ds in BNCI:
        try:
            acc = per_subject(root / "eog_control_loso", dataset=ds)
        except FileNotFoundError:
            acc = pd.Series(dtype=float)
        rows.append(_paired_greater("H1", ds, acc, pd.Series(0.5, index=acc.index),
                                    "Wilcoxon one-sided, EOG-only acc > 0.5"))
    return rows


def h2_regression(root: Path) -> list[dict]:
    """H2: EOG regression lowers MI accuracy (session protocol, 7-30 Hz, EEGNet), 2a and 2b."""
    rows = []
    for ds in BNCI:
        try:
            none = per_subject(root / "session_bipolar3_no_eog", PRIMARY, ds)
            reg = per_subject(root / "session_bipolar3_regression_eog", PRIMARY, ds)
        except FileNotFoundError:
            none = reg = pd.Series(dtype=float)
        rows.append(_paired_greater("H2", ds, none, reg,
                                    f"Wilcoxon one-sided, {PRIMARY} none > regression"))
    return rows


def h3_window(root: Path) -> list[dict]:
    """H3: dropping 0-0.5 s costs more in PhysioNet (lateral cue) than in 2a/2b (central cue).
    Per subject: acc(0-4 s) - acc(0.5-4 s), cross-subject protocol, EEGNet; one-sided
    Mann-Whitney U, PhysioNet > 2a and 2b pooled (different subjects, so unpaired)."""
    try:
        phy = (per_subject(root / "window0_within_physionet", PRIMARY, "physionet")
               - per_subject(root / "within_bipolar3_highpass_physionet", PRIMARY, "physionet"))
        bnci = pd.concat([per_subject(root / "window0_within_bnci", PRIMARY, ds)
                          - per_subject(root / "within_bipolar3_highpass_bnci", PRIMARY, ds)
                          for ds in BNCI])
    except FileNotFoundError:
        phy = bnci = pd.Series(dtype=float)
    return [h3_test(phy, bnci)]


def h3_test(phy: pd.Series, bnci: pd.Series) -> dict:
    """The H3 test on per-subject window drops (also used by scripts/split_sensitivity.py)."""
    test = f"Mann-Whitney one-sided, {PRIMARY} drop PhysioNet > 2a+2b"
    phy, bnci = phy.dropna().to_numpy(), bnci.dropna().to_numpy()
    if len(phy) < 2 or len(bnci) < 2:
        return _row("H3", "physionet vs bnci", test, len(phy) + len(bnci), np.nan,
                    (np.nan, np.nan), np.nan, np.nan, "missing")
    u = stats.mannwhitneyu(phy, bnci, alternative="greater")
    rbc = 2 * u.statistic / (len(phy) * len(bnci)) - 1          # rank-biserial for U
    diff = phy.mean() - bnci.mean()
    se = np.sqrt(phy.var(ddof=1) / len(phy) + bnci.var(ddof=1) / len(bnci))
    dof = se**4 / ((phy.var(ddof=1) / len(phy)) ** 2 / (len(phy) - 1)
                   + (bnci.var(ddof=1) / len(bnci)) ** 2 / (len(bnci) - 1))
    half = stats.t.ppf(0.975, dof) * se                          # Welch interval of the difference
    return _row("H3", "physionet vs bnci", test, len(phy) + len(bnci), float(diff),
                (diff - half, diff + half), float(rbc), float(u.pvalue))


def h4_hands_feet(root: Path) -> list[dict]:
    """H4: the horizontal eye proxy (F7 - F8, 0.5-4 Hz, 0-4 s) decodes left/right better than
    hands/feet in the same PhysioNet subjects (scripts/run_hands_feet_control.py, heog_lda)."""
    try:
        f = root / "hands_feet_control"
        lr = per_subject(f, "heog_lda", task="left_right", band="0.5-4", tmin=0.0)
        hf = per_subject(f, "heog_lda", task="hands_feet", band="0.5-4", tmin=0.0)
    except FileNotFoundError:
        lr = hf = pd.Series(dtype=float)
    return [_paired_greater("H4", "physionet", lr, hf,
                            "Wilcoxon one-sided, heog_lda left_right > hands_feet")]


def run(root: Path) -> pd.DataFrame:
    res = pd.DataFrame(h1_eog_only(root) + h2_regression(root) + h3_window(root)
                       + h4_hands_feet(root))
    ok = res.status == "ok"
    adj = holm({str(i): p for i, p in res.loc[ok, "p"].items()})
    res["p_holm"] = [adj.get(str(i), np.nan) for i in res.index]
    res["significant"] = res.p_holm < 0.05
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="output root of run_paper_night.sh")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run(Path(a.root))
    res.to_csv(out / "confirmatory.csv", index=False)
    n_ok = int((res.status == "ok").sum())
    (out / "report.md").write_text(
        "# Confirmatory tests (scripts/confirmatory_tests.py, docs/paper/HYPOTHESES.md)\n\n"
        f"Holm over {n_ok} tests; effect = mean difference (accuracy), CI 95%.\n\n"
        + res.round(4).to_markdown(index=False) + "\n")
    print(res.round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
