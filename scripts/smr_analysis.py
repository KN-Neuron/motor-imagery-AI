"""Does a resting-state SMR predictor explain who decodes well? (PhysioNet, no training here)

    python scripts/smr_analysis.py --data-dir ~/documents/datasets/eegmmidb \
        --runs eegnet=results/paper/within_bipolar3_highpass_physionet \
               eye=results/paper/hands_feet_control --out results/paper/smr

Per subject: the SMR predictor (src/eval/smr.py, an approximation of Blankertz et al. 2010,
NeuroImage 51:1303, doi:10.1016/j.neuroimage.2010.03.022: Laplacian C3/C4, PSD, power-law floor,
peak above it in 8-15 Hz) from run R01 (one minute of rest, eyes open). It is correlated (Spearman,
95% bootstrap CI over subjects) with the per-subject accuracy of every condition of the given runs
(``label=dir`` with a per_subject.csv carrying ``subject_uid``; conditions are label:pipeline).
Expectation: the predictor tracks genuine motor imagery, so it should correlate with motor-channel
accuracy after ocular regression more than with eye-proxy accuracy. Descriptive, not a hypothesis
test of the paper (docs/paper/HYPOTHESES.md). Writes smr_per_subject.csv, correlations.csv,
report.md and smr_scatter.png.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loader import find_edf_files  # noqa: E402
from src.eval.smr import LAPLACE, smr_predictor  # noqa: E402
from src.eval.stats import bootstrap_ci  # noqa: E402

log = logging.getLogger("smr_analysis")
REST_RUN = "R01"  # baseline, eyes open


def smr_table(data_dir: str, run: str = REST_RUN) -> pd.DataFrame:
    """SMR predictor per subject from the rest run; subjects without the channels are skipped."""
    import mne

    files = find_edf_files(data_dir, [run])
    needed = {c for centre, nb in LAPLACE.values() for c in (centre, *nb)}
    rows = []
    for sid in sorted(files, key=int):
        raw = mne.io.read_raw_edf(files[sid][0], preload=True, verbose=False)
        if not needed <= set(raw.ch_names):
            log.warning("S%s: missing Laplacian channels, skipped", sid)
            continue
        rows.append(
            dict(
                subject_uid=f"physionet:{int(sid):02d}",
                smr=smr_predictor(raw.get_data(), raw.ch_names, raw.info["sfreq"]),
                sfreq=raw.info["sfreq"],
                seconds=raw.times[-1],
            )
        )
    return pd.DataFrame(rows)


def load_accuracy(label: str, path: Path) -> pd.DataFrame:
    per = pd.read_csv(path / "per_subject.csv")
    if "subject_uid" not in per:
        raise SystemExit(
            f"{path}: per_subject.csv has no subject_uid (rerun with the current code)"
        )
    per = per[per.subject_uid.astype(str).str.startswith("physionet:")].copy()
    per["pipeline"] = per["pipeline"].astype(str).str.split("|").str[0]
    for col in ("task", "band", "tmin"):  # hands_feet_control: one row per task, band and window
        if col in per:
            per["pipeline"] = per["pipeline"] + f"@{col}=" + per[col].astype(str)
    per["condition"] = label + ":" + per["pipeline"]
    return per.groupby(["condition", "subject_uid"], as_index=False).acc.mean()


def spearman_ci(x, y, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = stats.spearmanr(x, y)
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.randint(0, len(x), len(x))
        r = stats.spearmanr(x[i], y[i])[0]
        if np.isfinite(r):
            boots.append(r)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(rho), float(p), float(lo), float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", required=True, help="PhysioNet EDF directory with run R01")
    ap.add_argument("--runs", nargs="+", required=True, help="label=results_dir")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    smr = smr_table(a.data_dir)
    if smr.empty:
        raise SystemExit(
            f"no subject with run {REST_RUN} in {a.data_dir} (make paper-fetch downloads it)"
        )
    smr.to_csv(out / "smr_per_subject.csv", index=False)
    runs = [spec.split("=", 1) for spec in a.runs]
    acc = pd.concat([load_accuracy(label, Path(path)) for label, path in runs], ignore_index=True)
    rows = []
    for cond, g in acc.groupby("condition"):
        m = g.merge(smr, on="subject_uid")
        if len(m) < 5:
            continue
        rho, p, lo, hi = spearman_ci(m.smr, m.acc)
        rows.append(dict(condition=cond, n_subjects=len(m), spearman=rho, ci_lo=lo, ci_hi=hi, p=p))
    corr = pd.DataFrame(rows)
    corr.to_csv(out / "correlations.csv", index=False)
    lo, hi = bootstrap_ci(smr.smr.values)
    L = [
        "# SMR predictor vs decoding accuracy (generated by scripts/smr_analysis.py)\n",
        f"Rest run {REST_RUN} (eyes open), {len(smr)} subjects; "
        f"predictor mean {smr.smr.mean():.3f} "
        f"[{lo:.3f}, {hi:.3f}]. Approximation of Blankertz et al. 2010 "
        "(doi:10.1016/j.neuroimage.2010.03.022); Spearman rho with 95% bootstrap CI over subjects. "
        "Descriptive, not part of the confirmatory family.\n",
        "| condition | N | rho [95% CI] | p |",
        "|---|---|---|---|",
    ]
    for r in corr.itertuples():
        L.append(
            f"| {r.condition} | {r.n_subjects} | {r.spearman:.2f} "
            f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}] | {r.p:.2g} |"
        )
    if not a.no_figures and len(corr):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        conds = list(corr.condition)
        fig, axes = plt.subplots(1, len(conds), figsize=(3.2 * len(conds), 3), squeeze=False)
        for ax, cond in zip(axes[0], conds):
            m = acc[acc.condition == cond].merge(smr, on="subject_uid")
            ax.scatter(m.smr, 100 * m.acc, s=10, alpha=0.7)
            ax.set_title(re.sub(r"(.{28})", r"\1\n", cond), fontsize=7)
            ax.set_xlabel("SMR predictor")
        axes[0][0].set_ylabel("accuracy per subject (%)")
        fig.tight_layout()
        fig.savefig(out / "smr_scatter.png", dpi=150)
        plt.close(fig)
        L.append("\n![SMR scatter](smr_scatter.png)\n")
    (out / "report.md").write_text("\n".join(L))
    print(corr.round(3).to_string(index=False))
    return smr, corr


if __name__ == "__main__":
    main()
