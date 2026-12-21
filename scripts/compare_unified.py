"""Paper tables and tests from several ``run_unified.py`` result directories (no training here).

    python scripts/compare_unified.py \
        --runs hp=results/unified/within_bipolar3_highpass \
               reg=results/unified/within_bipolar3_regression_eog \
        --reference hp:csp_lda --out results/compare/eog_ablation

A condition is ``<run label>:<pipeline>``. Subjects are matched by ``subject_uid`` within each
dataset; the subject is the independent unit (seeds are averaged inside ``run_unified``). Writes:
conditions.csv (long table), summary.csv, paired.csv, omnibus.csv, report.md,
per_subject_<dataset>.png.

Tests: per subject exact binomial vs chance (``n_correct`` rounded down when it is a seed mean);
per condition one-sided Wilcoxon vs chance; per dataset Friedman over conditions (>= 3, complete
subjects) and paired Wilcoxon (two-sided) vs ``--reference`` or all pairs, Holm within each dataset;
effect size: matched-pairs rank-biserial; CIs: bootstrap over subjects. Information transfer rate
(Wolpaw) per subject, mean over subjects. The number of classes K of each run comes from its
run_meta.json (chance = 1 / K); tests compare only runs with the same K.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import (  # noqa: E402
    above_chance,
    binomial_threshold,
    friedman,
    holm,
    mean_ci,
    n_correct_for_test,
    paired_wilcoxon,
    rank_biserial_paired,
    significant,
    wolpaw_itr,
)

log = logging.getLogger("compare_unified")


def load_run(label: str, path: Path) -> pd.DataFrame:
    """per_subject.csv of one run -> long table (run, pipeline, condition, dataset, subject_uid)."""
    per = pd.read_csv(path / "per_subject.csv")
    meta_f = path / "run_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    protocol = meta.get("protocol") or meta.get("args", {}).get("mode")
    # number of classes per dataset from the loader info (older runs and the EOG control: binary)
    k_by_ds = {ds: len(i["class_names"]) for ds, i in (meta.get("info") or {}).items()
               if isinstance(i, dict) and i.get("class_names")}
    if "subject_uid" not in per:
        if per["subject"].astype(str).str.contains(":").all():
            per["subject_uid"] = per["subject"].astype(str)
        else:  # older within-mode runs saved run-local codes 0..n-1 (order of loading)
            log.warning(
                "%s: no subject_uid column, pairing by run-local subject code (same subject set "
                "and loading order required); rerun with the current run_unified.py to fix",
                path,
            )
            per["subject_uid"] = per["dataset"].astype(str) + ":code" + per["subject"].astype(str)
    per["pipeline"] = per["pipeline"].astype(str).str.split("|").str[0]
    per["run"] = label
    per["protocol"] = protocol or "unknown"
    per["condition"] = label + ":" + per["pipeline"]
    per["n_classes"] = per["dataset"].map(k_by_ds).fillna(2).astype(int)
    for col in ("bal_acc", "kappa"):
        if col not in per:
            per[col] = np.nan
    return per[
        [
            "run",
            "protocol",
            "pipeline",
            "condition",
            "dataset",
            "subject_uid",
            "n_trials",
            "n_correct",
            "acc",
            "bal_acc",
            "kappa",
            "n_classes",
        ]
    ]


def summary_table(long: pd.DataFrame, alpha: float, chance_override: float | None) -> pd.DataFrame:
    """Chance per condition = 1 / number of classes of that run, unless ``chance_override``."""
    rows = []
    for (ds, cond), g in long.groupby(["dataset", "condition"], sort=True):
        k = int(g.n_classes.iloc[0])
        chance = chance_override or 1.0 / k
        lo, hi = mean_ci(g.acc.values)
        sig = significant(n_correct_for_test(g.n_correct), g.n_trials.astype(int), alpha, chance)
        n_tr = int(g.n_trials.median())
        rows.append(
            dict(
                dataset=ds,
                condition=cond,
                protocol=g.protocol.iloc[0],
                n_classes=k,
                chance=chance,
                n_subjects=len(g),
                mean=g.acc.mean(),
                ci_lo=lo,
                ci_hi=hi,
                median=g.acc.median(),
                sd=g.acc.std(ddof=1),
                min=g.acc.min(),
                max=g.acc.max(),
                median_trials=n_tr,
                subject_threshold=binomial_threshold(n_tr, alpha, chance),
                frac_subjects_significant=float(sig.mean()),
                p_group_above_chance=above_chance(g.acc.values, chance)["p"],
                bal_acc=g.bal_acc.mean(),
                kappa=g.kappa.mean(),
                # Wolpaw ITR per subject, then mean over subjects
                itr_bits=float(np.mean(itr := wolpaw_itr(g.acc.values, k))),
                itr_ci_lo=mean_ci(itr)[0],
                itr_ci_hi=mean_ci(itr)[1],
                # ITR of the mean accuracy: lower than the mean ITR (convex curve, zero at chance)
                itr_of_mean_acc=float(wolpaw_itr(g.acc.mean(), k)),
            )
        )
    return pd.DataFrame(rows)


def paired_table(long: pd.DataFrame, reference: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired, omni = [], []
    # accuracies with different numbers of classes are not comparable: test only within one K
    for (ds, k), g in long.groupby(["dataset", "n_classes"], sort=True):
        wide = g.pivot_table(index="subject_uid", columns="condition", values="acc")
        conds = list(wide.columns)
        if reference is not None and reference not in conds:
            log.warning("%s: reference %s not present, comparing all pairs", ds, reference)
        pairs = (
            [(c, reference) for c in conds if c != reference]
            if reference in conds
            else list(itertools.combinations(conds, 2))
        )
        rows = []
        for a_, b_ in pairs:
            both = wide[[a_, b_]].dropna()
            if len(both) < 2:
                continue
            w = paired_wilcoxon(both[a_], both[b_])
            d = both[a_] - both[b_]
            rows.append(
                dict(
                    dataset=ds,
                    n_classes=k,
                    condition=a_,
                    versus=b_,
                    n_pairs=len(both),
                    mean_diff=w["mean_diff"],
                    diff_ci_lo=w["diff_ci"][0],
                    diff_ci_hi=w["diff_ci"][1],
                    median_diff=float(d.median()),
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                    rank_biserial=rank_biserial_paired(both[a_], both[b_]),
                    p=w["p"],
                )
            )
        adj = holm({i: r["p"] for i, r in enumerate(rows)})
        for i, r in enumerate(rows):
            r["p_holm"] = adj[i]
        paired += rows
        complete = wide.dropna()
        if complete.shape[1] >= 3 and len(complete) >= 2:
            omni.append(
                dict(dataset=ds, n_classes=k, conditions=" | ".join(complete.columns),
                     **friedman(complete))
            )
    return pd.DataFrame(paired), pd.DataFrame(omni)


def plot_dataset(g: pd.DataFrame, s: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = sorted(g.condition.unique())
    wide = g.pivot_table(index="subject_uid", columns="condition", values="acc")[conds] * 100
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(conds), 4))
    x = np.arange(len(conds))
    for _, row in wide.iterrows():
        ax.plot(x, row.values, color="0.75", lw=0.8, marker="o", ms=3, zorder=1)
    ax.plot(x, wide.mean().values, color="k", lw=2, marker="D", ms=6, label="mean", zorder=2)
    for c in sorted(set(s.chance)):
        ax.axhline(100 * c, color="0.4", ls=":", lw=1, label=f"chance ({100 * c:.0f}%)")
    thr = s.subject_threshold.median()
    if np.isfinite(thr):
        ax.axhline(
            100 * thr,
            color="tab:red",
            ls="--",
            lw=1,
            label=f"p<0.05 per subject ({100 * thr:.0f}%)",
        )
    ax.set_xticks(x, conds, rotation=30, ha="right")
    ax.set_ylabel("accuracy per subject (%)")
    ax.set_title(g.dataset.iloc[0])
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_markdown(
    summ: pd.DataFrame, paired: pd.DataFrame, omni: pd.DataFrame, runs: dict, figs: list
) -> str:
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    L = [
        "# Comparison of unified runs (generated by scripts/compare_unified.py)\n",
        "Runs: " + ", ".join(f"`{k}` = `{v}`" for k, v in runs.items()) + "\n",
        "Subject = independent unit; CI = 95% over subjects (t interval below 30 subjects, "
        "bootstrap above); accuracies in %. ITR: Wolpaw et al. 2002 "
        "(doi:10.1016/S1388-2457(02)00057-3), per subject, 0 at or below chance, then averaged; "
        "the mean is higher than the ITR of the mean accuracy (convex curve, cut at zero), "
        "so both are given.\n",
    ]
    protocols = sorted(set(summ.protocol))
    if len(protocols) > 1:
        L.append(f"**Warning:** runs mix protocols {protocols}; do not compare them in one test.\n")
    for ds, s in summ.groupby("dataset"):
        L += [f"## {ds}\n"]
        if s.n_classes.nunique() > 1:
            L.append(
                f"Runs with {sorted(set(s.n_classes))} classes: accuracies are not comparable "
                "across them (different chance); compare ITR and kappa, paired tests are run only "
                "within the same number of classes.\n"
            )
        L += [
            "| condition | K | N | mean [CI] | median | SD | range | kappa | % subj. significant | "
            "p group > chance | ITR bit/trial [CI] | ITR of mean acc. |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in s.iterrows():
            L.append(
                f"| {r.condition} | {r.n_classes} | {r.n_subjects} | "
                f"{pct(r['mean'])} [{pct(r.ci_lo)}, {pct(r.ci_hi)}] | "
                f"{pct(r['median'])} | {pct(r.sd)} | {pct(r['min'])}-{pct(r['max'])} | "
                f"{r.kappa:.3f} | "
                f"{pct(r.frac_subjects_significant)} | {r.p_group_above_chance:.2g} | "
                f"{r.itr_bits:.3f} [{r.itr_ci_lo:.3f}, {r.itr_ci_hi:.3f}] | "
                f"{r.itr_of_mean_acc:.3f} |"
            )
        for k, sk in s.groupby("n_classes"):
            thr = sk.subject_threshold.median()
            L.append(
                f"\nPer-subject threshold, {k} classes, at the median number of test trials "
                f"({int(sk.median_trials.median())}):"
                f" {pct(thr) if np.isfinite(thr) else 'unreachable'}%."
            )
        L.append("")
        o = omni[omni.dataset == ds] if len(omni) else omni
        for _, r in o.iterrows():
            L.append(
                f"Friedman over {r.k} conditions, {r.n_subjects} subjects: chi2 = {r.chi2:.2f}, "
                f"p = {r.p:.3g}.\n"
            )
        p = paired[paired.dataset == ds] if len(paired) else paired
        if len(p):
            L += [
                "| condition | vs | N | mean diff (pp) [CI] | W/T/L | r (rank-biserial) | p "
                "| p (Holm) |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for _, r in p.iterrows():
                L.append(
                    f"| {r.condition} | {r.versus} | {r.n_pairs} | {100 * r.mean_diff:.2f} "
                    f"[{100 * r.diff_ci_lo:.2f}, {100 * r.diff_ci_hi:.2f}] | "
                    f"{r.wins}/{r.ties}/{r.losses} | "
                    f"{r.rank_biserial:.2f} | {r.p:.3g} | {r.p_holm:.3g} |"
                )
            L.append("")
        for f in figs:
            if f.stem == f"per_subject_{ds}":
                L.append(f"![{ds}]({f.name})\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--runs", nargs="+", required=True, help="label=results_dir (label must not contain ':')"
    )
    ap.add_argument(
        "--reference", help="condition '<label>:<pipeline>' to compare against; default all pairs"
    )
    ap.add_argument(
        "--pipelines",
        nargs="+",
        default=None,
        help="keep only these pipelines (e.g. one model across EOG variants); default all",
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--chance", type=float, default=None,
                    help="override chance level; default 1 / number of classes of each run")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    runs = {}
    for spec in a.runs:
        label, sep, path = spec.partition("=")
        if not sep or ":" in label or not label:
            raise SystemExit(f"bad --runs entry {spec!r}; use label=path")
        runs[label] = path
    long = pd.concat([load_run(k, Path(v)) for k, v in runs.items()], ignore_index=True)
    if a.pipelines:
        long = long[long.pipeline.isin(a.pipelines)]
        if long.empty:
            raise SystemExit(f"no rows left for pipelines {a.pipelines}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = summary_table(long, a.alpha, a.chance)
    paired, omni = paired_table(long, a.reference)
    figs = []
    if not a.no_figures:
        for ds, g in long.groupby("dataset"):
            f = out / f"per_subject_{ds}.png"
            plot_dataset(g, summ[summ.dataset == ds], f)
            figs.append(f)
    long.to_csv(out / "conditions.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    omni.to_csv(out / "omnibus.csv", index=False)
    (out / "report.md").write_text(to_markdown(summ, paired, omni, runs, figs))
    log.info(
        "wrote %s/{conditions,summary,paired,omnibus}.csv, report.md, %d figures", out, len(figs)
    )
    return summ, paired, omni


if __name__ == "__main__":
    main()
