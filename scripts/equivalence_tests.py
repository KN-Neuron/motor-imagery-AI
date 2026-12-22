"""Equivalence, sensitivity and pooled effects for the paper run (no training here).

    python scripts/equivalence_tests.py --root results/paper --out results/paper/equivalence

Added after the runs (post hoc, docs/paper/HYPOTHESES.md): several conclusions of the paper are
"no difference" (EOG regression, EA vs z-score, exclusion list), which a non-significant test does
not show. Three outputs, all from files already written by scripts/run_paper_night.sh:

- equivalence.csv: every paired comparison of the compare_* tables, with a TOST equivalence test
  (paired t, margin +-MARGIN), the 90% interval and the smallest margin equivalence would hold at
  (``bound``), Holm over the whole table.
- confirmatory_power.csv: for each confirmatory test (scripts/confirmatory_tests.py) the minimal
  detectable effect at 80% power, nominal alpha and the first Holm step (alpha / 6).
- pooled_effects.csv: one estimate per preprocessing decision and dataset, averaged over the models
  and protocols it was tested in (cell = model x protocol): each subject's differences are averaged
  over cells, then the mean over subjects with a 95% interval (src.eval.stats.mean_ci) and a
  two-sided signed-rank test and a TOST on the same subject means, each Holm over the table.
  The subject stays the unit, as everywhere in the paper. It generalizes to these models and
  protocols, not to new ones.
Only pairs listed in DECISIONS are used (not EOG-only vs EEG, nor binary vs four classes).
Writes report.md with the three tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.confirmatory_tests import BNCI, PRIMARY, per_subject  # noqa: E402
from src.eval.stats import holm, mde_paired, mean_ci, paired_wilcoxon, tost_paired  # noqa: E402

MARGIN = 0.02          # 2 pp: chosen after the runs, reported as such
N_CONFIRMATORY = 6     # size of the confirmatory Holm family

# (variant run label, reference run label) of compare_unified -> decision
DECISIONS = {
    ("none", "zscore"): "normalizacja: brak zamiast z-score",
    ("ea", "zscore"): "normalizacja: EA zamiast z-score",
    ("zscore_calib", "zscore"): "normalizacja z 20 pierwszych prób (z-score)",
    ("ea_calib", "zscore"): "normalizacja z 20 pierwszych prób (EA)",
    ("reg", "none"): "regresja EOG, pasmo 7–30 Hz",
    ("reg", "hp"): "regresja EOG zamiast filtra 1 Hz, 7–30 Hz",
    ("wbreg", "wbnone"): "regresja EOG, pasmo 0,5–30 Hz",
    ("wbhp", "wbnone"): "filtr górnoprzep. 1 Hz, pasmo 0,5–30 Hz",
    ("wbnone", "none"): "pasmo 0,5–30 Hz zamiast 7–30 Hz",
    ("w0", "w05"): "okno 0–4 s zamiast 0,5–4 s",
    ("none", "koellod"): "wykluczenia osób: żadne zamiast Koellod",
    ("extended", "koellod"): "wykluczenia osób: rozszerzone",
    ("transfer", "loso"): "transfer z PhysioNet zamiast LOSO",
    ("session", "loso"): "protokół sesyjny zamiast LOSO",
}


def paired_diffs(root: Path) -> pd.DataFrame:
    """Per-subject differences of every (condition, versus) pair in root/compare_*/paired.csv.
    A pair present in two tables (reg vs none: compare_session and compare_band) is kept once."""
    out = []
    for f in sorted(root.glob("compare_*/paired.csv")):
        pairs = pd.read_csv(f)
        if pairs.empty:
            continue
        cond = pd.read_csv(f.parent / "conditions.csv")
        for r in pairs.itertuples():
            g = cond[(cond.dataset == r.dataset) & (cond.n_classes == r.n_classes)]
            a = g[g.condition == r.condition].set_index("subject_uid")
            b = g[g.condition == r.versus].set_index("subject_uid")
            acc_a, acc_b = a.acc.align(b.acc, join="inner")
            decision = DECISIONS.get((r.condition.split(":")[0], r.versus.split(":")[0]))
            if decision is None:
                continue
            out.append(pd.DataFrame(dict(
                table=f.parent.name, dataset=r.dataset, condition=r.condition, versus=r.versus,
                decision=decision,
                model=a.pipeline.iloc[0], protocol=a.protocol.iloc[0],
                subject_uid=acc_a.index, diff=(acc_a - acc_b).to_numpy())))
    d = pd.concat(out, ignore_index=True)
    return d.drop_duplicates(["dataset", "condition", "versus", "subject_uid", "model", "protocol"])


def equivalence_table(diffs: pd.DataFrame, margin: float) -> pd.DataFrame:
    rows = []
    for (dec, ds, model, proto, cond, vs), g in diffs.groupby(
            ["decision", "dataset", "model", "protocol", "condition", "versus"], sort=True):
        t = tost_paired(g["diff"], np.zeros(len(g)), margin)
        rows.append(dict(decision=dec, dataset=ds, model=model, protocol=proto, condition=cond,
                         versus=vs, n=len(g), mean_diff=t["mean_diff"], ci90_lo=t["ci"][0],
                         ci90_hi=t["ci"][1], bound=t["bound"], p_tost=t["p"]))
    eq = pd.DataFrame(rows)
    eq["p_tost_holm"] = pd.Series(holm(eq.p_tost.to_dict()))
    eq["equivalent"] = eq.p_tost_holm < 0.05
    return eq


def confirmatory_power(root: Path) -> pd.DataFrame:
    """Minimal detectable effect of each confirmatory test, from the same per-subject data
    (paths and models as in scripts/confirmatory_tests.py)."""
    effects = {}
    for ds in BNCI:
        effects[("H1", ds)] = per_subject(root / "eog_control_loso", dataset=ds) - 0.5
        none = per_subject(root / "session_bipolar3_no_eog", PRIMARY, ds)
        reg = per_subject(root / "session_bipolar3_regression_eog", PRIMARY, ds)
        effects[("H2", ds)] = (none - reg).dropna()
    f = root / "hands_feet_control"
    effects[("H4", "physionet")] = (
        per_subject(f, "heog_lda", task="left_right", band="0.5-4", tmin=0.0)
        - per_subject(f, "heog_lda", task="hands_feet", band="0.5-4", tmin=0.0)).dropna()
    rows = []
    for (h, ds), d in effects.items():
        sd, n = float(d.std(ddof=1)), len(d)
        rows.append(dict(hypothesis=h, dataset=ds, n=n, effect=float(d.mean()), sd=sd,
                         mde=mde_paired(sd, n, 0.05, alternative="greater"),
                         mde_holm=mde_paired(sd, n, 0.05 / N_CONFIRMATORY, alternative="greater")))
    # H3: two independent groups (per-subject window drops, PhysioNet vs 2a + 2b), normal approx.
    drop = lambda base, w0, ds: (per_subject(root / w0, PRIMARY, ds)  # noqa: E731
                                 - per_subject(root / base, PRIMARY, ds)).dropna()
    phy = drop("within_bipolar3_highpass_physionet", "window0_within_physionet", "physionet")
    bnci = pd.concat([drop("within_bipolar3_highpass_bnci", "window0_within_bnci", ds)
                      for ds in BNCI])
    se = np.sqrt(phy.var(ddof=1) / len(phy) + bnci.var(ddof=1) / len(bnci))
    z = lambda a: stats.norm.isf(a) + stats.norm.isf(0.2)  # noqa: E731
    rows.append(dict(hypothesis="H3", dataset="physionet vs bnci", n=len(phy) + len(bnci),
                     effect=float(phy.mean() - bnci.mean()), sd=np.nan, mde=float(z(0.05) * se),
                     mde_holm=float(z(0.05 / N_CONFIRMATORY) * se)))
    return pd.DataFrame(rows)


def pooled_effects(diffs: pd.DataFrame, margin: float) -> pd.DataFrame:
    rows = []
    for (dec, ds), g in diffs.groupby(["decision", "dataset"], sort=True):
        per_subj = g.groupby("subject_uid")["diff"].mean()
        lo, hi = mean_ci(per_subj)
        w = paired_wilcoxon(per_subj, np.zeros(len(per_subj)))
        t = tost_paired(per_subj, np.zeros(len(per_subj)), margin)
        rows.append(dict(decision=dec, dataset=ds,
                         n_cells=(g.model + " / " + g.protocol).nunique(),
                         n_subjects=len(per_subj), estimate=float(per_subj.mean()), ci_lo=lo,
                         ci_hi=hi, p=w["p"], p_tost=t["p"], bound=t["bound"]))
    pe = pd.DataFrame(rows)
    pe["p_holm"] = pd.Series(holm(pe.p.to_dict()))
    pe["p_tost_holm"] = pd.Series(holm(pe.p_tost.to_dict()))
    return pe


def to_markdown(eq: pd.DataFrame, cp: pd.DataFrame, pe: pd.DataFrame, margin: float) -> str:
    pp = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    L = ["# Równoważność, moc i efekty zbiorcze (post hoc)\n",
         f"Margines równoważności ±{100 * margin:.0f} pp, ustalony po runach.\n",
         "## Moc testów konfirmacyjnych\n",
         "| H | zbiór | n | efekt [pp] | MDE α=0,05 [pp] | MDE α=0,05/6 [pp] |",
         "|---|---|---|---|---|---|"]
    L += [f"| {r.hypothesis} | {r.dataset} | {r.n} | {pp(r.effect)} | {100 * r.mde:.1f} | "
          f"{100 * r.mde_holm:.1f} |" for r in cp.itertuples()]
    L += ["\n## Efekt zbiorczy decyzji (średnia po modelach i protokołach, jednostka = osoba)\n",
          "| decyzja | zbiór | komórki | osoby | efekt [pp] | 95% CI | p Holm | granica równ. [pp] "
          f"| TOST ±{100 * margin:.0f} pp, p Holm |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.decision} | {r.dataset} | {r.n_cells} | {r.n_subjects} | {pp(r.estimate)} | "
          f"{pp(r.ci_lo)} … {pp(r.ci_hi)} | {r.p_holm:.3g} | {100 * r.bound:.1f} | "
          f"{r.p_tost_holm:.3g} |" for r in pe.itertuples()]
    s = eq.groupby(["decision", "dataset"]).agg(
        n=("equivalent", "size"), n_eq=("equivalent", "sum"), max_bound=("bound", "max"))
    L += ["\n## Równoważność per decyzja\n",
          "| decyzja | zbiór | porównań | równoważne (Holm) | najszersza granica [pp] |",
          "|---|---|---|---|---|"]
    L += [f"| {d} | {ds} | {int(r.n)} | {int(r.n_eq)} | {100 * r.max_bound:.1f} |"
          for (d, ds), r in s.iterrows()]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="output root of run_paper_night.sh")
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    diffs = paired_diffs(root)
    eq, cp = equivalence_table(diffs, a.margin), confirmatory_power(root)
    pe = pooled_effects(diffs, a.margin)
    diffs.to_csv(out / "paired_diffs.csv", index=False)
    eq.to_csv(out / "equivalence.csv", index=False)
    cp.to_csv(out / "confirmatory_power.csv", index=False)
    pe.to_csv(out / "pooled_effects.csv", index=False)
    (out / "report.md").write_text(to_markdown(eq, cp, pe, a.margin))
    print(f"wrote {out}: equivalence, confirmatory_power, pooled_effects, report.md")
    return eq, cp, pe


if __name__ == "__main__":
    main()
