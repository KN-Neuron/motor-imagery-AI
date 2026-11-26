"""Classification metrics and multi-model tests from one run directory (per_trial.csv).

    python scripts/report_stats.py --run results/final/mi_reg_mu_beta_nocue

Writes <run>/report_stats/: metrics.md, confusion.png, roc.png, subject_dist.png,
wilcoxon.csv, and (when >= 3 models) nemenyi.csv. With --compare-mm <mm_run>, also writes
mi_vs_mm.md and mi_vs_mm.csv.

Positive class = 1 (right hand). Metrics are computed per subject and seed, averaged over
seeds, then over subjects. Confusion matrices pool all trials and seeds (row-normalised).
Friedman + Nemenyi as in Demsar 2006 (JMLR 7:1-30), with SUBJECTS as blocks (one dataset,
not many datasets).
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_figures import md_table  # noqa: E402
from scripts.make_report_figures import AQUA, BLUE, GREY, ORANGE  # noqa: E402
from src.eval.stats import binomial_threshold, bootstrap_ci, holm, paired_wilcoxon, significant  # noqa: E402

PALETTE = (BLUE, ORANGE, AQUA, "#7c4dff", "#d95f02", GREY)


def _short_name(pipe: str) -> str:
    return (
        pipe.replace("|zscore_subject_channel", " (zscore)")
        .replace("|euclidean_alignment", " (EA)")
        .replace("|none", " (none)")
        .replace("eegnet", "EEGNet")
        .replace("csp_lda", "CSP+LDA")
        .replace("ts_lr", "TS+LR")
        .replace("shallow", "ShallowConvNet")
    )


def subject_metrics(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pipe, subj, seed), g in trials.groupby(["pipeline", "subject", "seed"]):
        both = g.y.nunique() == 2
        rows.append(dict(
            pipeline=pipe, subject=subj, seed=seed, acc=(g.y == g.pred).mean(),
            sensitivity=recall_score(g.y, g.pred, pos_label=1, zero_division=0),
            specificity=recall_score(g.y, g.pred, pos_label=0, zero_division=0),
            f1=f1_score(g.y, g.pred, pos_label=1, zero_division=0),
            auc=roc_auc_score(g.y, g.p_last) if both else np.nan,
            n_correct=(g.y == g.pred).sum(), n_trials=len(g)))
    return pd.DataFrame(rows).groupby(["pipeline", "subject"], as_index=False).mean(numeric_only=True)


def friedman_nemenyi(acc: pd.DataFrame):
    """``acc``: subjects x models. Returns (statistic, p, mean ranks (1 = best), pairwise Nemenyi table)."""
    acc = acc.dropna()
    n, k = acc.shape
    if k < 3:
        raise ValueError("Friedman needs at least 3 models")
    stat, p = stats.friedmanchisquare(*(acc[c] for c in acc))
    ranks = acc.rank(axis=1, ascending=False).mean().sort_values()
    se = np.sqrt(k * (k + 1) / (6 * n))
    cd_05 = float(stats.studentized_range.isf(0.05, k, np.inf) / np.sqrt(2) * se)
    pairs = [dict(a=a, b=b, rank_diff=ranks[b] - ranks[a],
                  p=stats.studentized_range.sf((ranks[b] - ranks[a]) / se * np.sqrt(2), k, np.inf))
             for a, b in itertools.combinations(ranks.index, 2)]
    return float(stat), float(p), ranks, pd.DataFrame(pairs), cd_05


def pairwise_wilcoxon(acc: pd.DataFrame) -> pd.DataFrame:
    """All pairwise two-sided paired Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    acc = acc.dropna()
    rows = []
    raw_p = {}
    for a, b in itertools.combinations(acc.columns, 2):
        res = paired_wilcoxon(acc[a].values, acc[b].values)
        key = f"{a} vs {b}"
        raw_p[key] = res["p"]
        rows.append(dict(
            a=a, b=b, mean_diff=res["mean_diff"],
            ci_lo=res["diff_ci"][0], ci_hi=res["diff_ci"][1], p_raw=res["p"],
        ))
    adj = holm(raw_p)
    for r in rows:
        r["p_holm"] = adj[f"{r['a']} vs {r['b']}"]
    return pd.DataFrame(rows)


def _plot_confusion(trials: pd.DataFrame, pipes: list[str], out_path: Path):
    ncol = min(3, len(pipes))
    nrow = int(np.ceil(len(pipes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, pipe in zip(axes.flat, pipes):
        g = trials[trials.pipeline == pipe]
        cm = confusion_matrix(g.y, g.pred, labels=[0, 1], normalize="true")
        ax.axis("on")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", color="white" if v > .5 else "black")
        ax.set_title(_short_name(pipe), fontsize=9)
        ax.set_xticks([0, 1], ["lewa", "prawa"])
        ax.set_yticks([0, 1], ["lewa", "prawa"])
        ax.set_xlabel("przewidziana", fontsize=8)
        ax.set_ylabel("rzeczywista", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_roc(trials: pd.DataFrame, pipes: list[str], summary: pd.DataFrame, out_path: Path):
    """Mean subject-level ROC curves (interpolated on 101-point FPR grid, +-1 SE)."""
    grid = np.linspace(0, 1, 101)
    auc_map = dict(zip(summary.pipeline, summary.auc))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for color, pipe in zip(PALETTE, pipes):
        g = trials[trials.pipeline == pipe]
        tprs = []
        for (_, _), sg in g.groupby(["subject", "seed"]):
            if sg.y.nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(sg.y, sg.p_last, pos_label=1)
            interp = np.interp(grid, fpr, tpr)
            interp[0] = 0.0
            tprs.append(interp)
        if not tprs:
            continue
        arr = np.asarray(tprs)
        m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax.plot(grid, m, color=color, lw=2, label=f"{_short_name(pipe)} (AUC = {auc_map[pipe]:.3f})")
        ax.fill_between(grid, np.clip(m - se, 0, 1), np.clip(m + se, 0, 1), color=color, alpha=.15, lw=0)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="poziom losowy (AUC = 0,500)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("1 - swoistość (FPR)")
    ax.set_ylabel("czułość (TPR)")
    ax.set_title("Krzywe ROC (średnia po osobach i ziarnach, ±1 SE)", fontsize=10)
    ax.grid(color="#e5e5e2", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_subject_dist(per: pd.DataFrame, pipes: list[str], out_path: Path):
    """Per-subject accuracy distribution across models with chance and binomial significance thresholds."""
    thresh = binomial_threshold(int(round(per.n_trials.median()))) * 100
    fig, ax = plt.subplots(figsize=(8.2, 0.9 * len(pipes) + 1.8))
    rng = np.random.RandomState(0)
    data = [per[per.pipeline == p].acc.values * 100 for p in pipes]
    positions = list(range(len(pipes)))
    ax.boxplot(data, positions=positions, orientation="horizontal", widths=0.45, showfliers=False,
               medianprops=dict(color=GREY, lw=1.8), boxprops=dict(color=GREY), whiskerprops=dict(color=GREY))
    for pos, color, vals in zip(positions, PALETTE, data):
        jitter = rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(vals, pos + jitter, color=color, alpha=0.55, s=16, edgecolors="none")
    ax.axvline(50.0, color=GREY, ls=":", lw=1.2, label="poziom losowy (50%)")
    ax.axvline(thresh, color=ORANGE, ls="--", lw=1.2, label=f"próg istotności p < 0,05 ({thresh:.1f}%)")
    ax.set_yticks(positions, [_short_name(p) for p in pipes], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("dokładność na osobie [%]")
    ax.set_title("Rozkład dokładności między osobami (N = 106)", fontsize=10, loc="left")
    ax.grid(axis="x", color="#e5e5e2", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_cd(ranks: pd.Series, cd: float, out_path: Path):
    """Demšar Critical Difference diagram for mean Friedman ranks (1 = best)."""
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * k + 1.5))
    ys = np.arange(k)
    ax.hlines(ys, 1, k, color="#e5e5e2", lw=1)
    for y, (name, r) in enumerate(ranks.items()):
        ax.plot(r, y, "o", color=BLUE, ms=8)
        ax.text(r, y - 0.22, f"{r:.2f}", ha="center", va="bottom", fontsize=8, color=GREY)
    ax.plot([1, 1 + cd], [-0.7, -0.7], color=ORANGE, lw=2.5)
    ax.plot([1, 1], [-0.8, -0.6], color=ORANGE, lw=2)
    ax.plot([1 + cd, 1 + cd], [-0.8, -0.6], color=ORANGE, lw=2)
    ax.text(1 + cd / 2, -0.85, f"CD (α=0,05) = {cd:.2f}", ha="center", va="bottom", fontsize=8, color=ORANGE)
    ax.set_yticks(ys, [_short_name(n) for n in ranks.index], fontsize=9)
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(-1.2, k - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("średnia ranga (1 = najlepszy)")
    ax.set_title("Średnie rangi i odległość krytyczna Nemenyi (CD)", fontsize=10, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def compare_mi_mm(mi_dir: Path, mm_dir: Path, out_dir: Path) -> Path:
    """Paired Wilcoxon + Holm comparing imagery vs movement on common pipelines."""
    mi_per = subject_metrics(pd.read_csv(mi_dir / "per_trial.csv"))
    mm_per = subject_metrics(pd.read_csv(mm_dir / "per_trial.csv"))
    common_pipes = sorted(set(mi_per.pipeline) & set(mm_per.pipeline))
    if not common_pipes:
        raise ValueError("No common pipelines between MI and MM runs")
    rows, raw_p = [], {}
    for pipe in common_pipes:
        a = mi_per[mi_per.pipeline == pipe].set_index("subject").acc
        b = mm_per[mm_per.pipeline == pipe].set_index("subject").acc
        common = a.index.intersection(b.index)
        w = paired_wilcoxon(b[common].values, a[common].values)
        raw_p[pipe] = w["p"]
        rows.append(dict(
            pipeline=pipe, n_subjects=len(common),
            mi_mean=float(a[common].mean()), mm_mean=float(b[common].mean()),
            diff_mm_minus_mi=w["mean_diff"], ci_lo=w["diff_ci"][0], ci_hi=w["diff_ci"][1],
            p_raw=w["p"],
        ))
    adj = holm(raw_p)
    for r in rows:
        r["p_holm"] = adj[r["pipeline"]]
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "mi_vs_mm.csv", index=False)
    md = ["# Porównanie: ruch wykonany (MM) vs wyobrażenie (MI)", "", md_table(df), ""]
    (out_dir / "mi_vs_mm.md").write_text("\n".join(md))
    return out_dir / "mi_vs_mm.md"


def run(run_dir: Path, compare_mm: Path | None = None) -> Path:
    trials = pd.read_csv(run_dir / "per_trial.csv")
    out = run_dir / "report_stats"
    out.mkdir(exist_ok=True)
    per = subject_metrics(trials)
    per["above_chance"] = significant(np.floor(per.n_correct), per.n_trials)
    cols = ["acc", "sensitivity", "specificity", "f1", "auc", "above_chance"]
    summary = per.groupby("pipeline")[cols].mean().sort_values("acc", ascending=False).reset_index()

    ci_rows = []
    for pipe in summary.pipeline:
        vals = per[per.pipeline == pipe].acc.values
        lo, hi = bootstrap_ci(vals)
        ci_rows.append(dict(pipeline=pipe, acc_ci_lo=lo, acc_ci_hi=hi, median_acc=float(np.median(vals))))
    summary = summary.merge(pd.DataFrame(ci_rows), on="pipeline")

    md = [f"# Metryki: {run_dir.name} (N = {per.subject.nunique()})", "",
          "above_chance = odsetek osób istotnie powyżej szansy (dwumianowy, p < 0,05).", "", md_table(summary)]

    pipes = list(summary.pipeline)
    _plot_confusion(trials, pipes, out / "confusion.png")
    _plot_roc(trials, pipes, summary, out / "roc.png")
    _plot_subject_dist(per, pipes, out / "subject_dist.png")

    acc_wide = per.pivot(index="subject", columns="pipeline", values="acc")[pipes]
    if len(pipes) >= 2:
        wdf = pairwise_wilcoxon(acc_wide)
        wdf.to_csv(out / "wilcoxon.csv", index=False)
        md += ["", "## Wilcoxon dla par (korekta Holma)", "", md_table(wdf)]

    if len(pipes) >= 3:
        stat, p, ranks, pairs, cd_05 = friedman_nemenyi(acc_wide)
        pairs.to_csv(out / "nemenyi.csv", index=False)
        _plot_cd(ranks, cd_05, out / "cd_diagram.png")
        md += ["", f"## Friedman: chi2 = {stat:.2f}, p = {p:.3g} (CD_0.05 = {cd_05:.3f})", "",
               "Średnie rangi (1 = najlepszy):", "",
               md_table(ranks.rename("rank").rename_axis("pipeline").reset_index()), "",
               "## Nemenyi (post-hoc)", "", md_table(pairs)]

    if compare_mm is not None:
        compare_mi_mm(run_dir, compare_mm, out)

    (out / "metrics.md").write_text("\n".join(md) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="directory with per_trial.csv")
    ap.add_argument("--compare-mm", default=None, help="optional movement run directory for paired MI vs MM test")
    print(run(Path(ap.parse_args().run), compare_mm=Path(ap.parse_args().compare_mm) if ap.parse_args().compare_mm else None))
