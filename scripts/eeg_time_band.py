"""EEG decoding resolved in time and in frequency bands (TODO 5.2).

    MNE_DATA=~/data/mne python scripts/eeg_time_band.py --data-dir ~/data/eegmmidb \\
        --out results/eeg_time_band [--part time|band|both]

Montage bipolar3 (the main analysis), linear pipelines csp_lda_k2 and ts_lr
(src/eval/pipelines.py), protocols of the main analysis: session (train -> test sessions,
``run_cross_session``) for 2a, 2b and Dreyer2023, cross-subject N-LNSO with 5 outer folds
(``run_nlnso``) for PhysioNet.

- time: 7-30 Hz, epochs -0.5-4 s cut into 0.5 s windows; causal (minimum-phase) and zero-phase
  band-pass. With the causal filter no later sample reaches a window, so accuracy before the cue
  must be at chance and the onset of decoding is not smeared backwards (Widmann et al. 2015,
  doi:10.1016/j.jneumeth.2014.08.002). Ocular removal: none.
- band: 0.5-4 s window, zero-phase band-pass delta 1-4, theta 4-8, mu 8-13, beta 13-30, gamma
  30-45 Hz; without and with ocular removal where it is valid (EOG regression in 2a and 2b, ICA in
  Dreyer2023: see scripts/eog_regression_qc.py). Gamma is the muscle / saccadic spike potential
  control: decoding there that disappears with ocular removal is not motor-cortex activity.

Per subject accuracy (one seed: the linear pipelines are deterministic). Tests: paired Wilcoxon of
removal vs none per (dataset, band, pipeline) and one-sided above-chance of the pre-cue window,
Holm within each family. Descriptive, outside the confirmatory family. Writes time.csv, band.csv
(per subject), time_summary.csv, band_summary.csv, tests.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_unified import cached_load  # noqa: E402

from src.datasets.dreyer import DREYER_FLAGGED, N_SUBJECTS  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import make_registry  # noqa: E402
from src.eval.sessions import SESSION_SPLITS, run_cross_session  # noqa: E402
from src.eval.stats import above_chance, holm, mean_ci, paired_wilcoxon  # noqa: E402

log = logging.getLogger("eeg_time_band")

BASE = yaml.safe_load(open(Path(__file__).resolve().parents[1]
                           / "configs/unified/bipolar3_no_eog.yaml"))["dataset"]
DATASETS = ("physionet", "bci_iv_2a", "bci_iv_2b", "dreyer2023")
PIPES = ("csp_lda_k2", "ts_lr")
WINDOWS = [(t, t + 0.5) for t in np.arange(-0.5, 4.0, 0.5)]
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "mu": (8.0, 13.0), "beta": (13.0, 30.0),
         "gamma": (30.0, 45.0)}
REMOVAL = {"bci_iv_2a": dict(eog="regression_eog", eog_fit="calibration"),
           "bci_iv_2b": dict(eog="regression_eog", eog_fit="calibration"),
           "dreyer2023": dict(eog="ica_eog", eog_derivation="bipolar")}
SUBJECTS = {"dreyer2023": tuple(s for s in range(1, N_SUBJECTS + 1) if s not in DREYER_FLAGGED)}


def evaluate(data, dataset: str, pipe: str) -> pd.DataFrame:
    """Per-subject accuracy of one pipeline under the dataset's main protocol."""
    make = make_registry()[pipe]
    if dataset in SESSION_SPLITS:
        tr, te = SESSION_SPLITS[dataset]
        per, _ = run_cross_session(data, make, pipe, tr, te)
        return per[["subject", "acc"]].rename(columns={"subject": "subject_uid"})
    codes, uniq = pd.factorize(data.meta.subject_uid)
    per, _ = run_nlnso(data.X, data.y, codes, make, pipe, n_outer=5)
    return pd.DataFrame(dict(subject_uid=uniq[per.subject], acc=per.acc.values))


def load(dataset: str, a, **over):
    cfg = dict(BASE, **over)
    subj = tuple(a.subjects) if a.subjects else SUBJECTS.get(dataset)
    if subj:
        cfg["subjects"] = subj
    if dataset == "physionet":
        cfg["data_dir"] = a.data_dir
    return cached_load(dataset, cfg, Path(a.cache_dir))


def time_part(a) -> pd.DataFrame:
    rows = []
    for ds in a.datasets:
        for causal in (True, False):
            data = load(ds, a, band=(7.0, 30.0), tmin=-0.5, tmax=4.0, causal=causal)
            sf = data.info["sfreq"]
            for t0, t1 in WINDOWS:
                i0, i1 = (int(round((t - (-0.5)) * sf)) for t in (t0, t1))
                win = dataclasses.replace(data, X=np.ascontiguousarray(data.X[:, :, i0:i1]))
                for p in a.pipelines:
                    per = evaluate(win, ds, p).assign(dataset=ds, pipeline=p, t0=t0, t1=t1,
                                                      filter="causal" if causal else "zero")
                    rows.append(per)
                log.info("time | %s | %s | %.1f-%.1f s | %s", ds, "causal" if causal else "zero",
                         t0, t1, " ".join(f"{r.pipeline.iloc[0]} {100 * r.acc.mean():.1f}"
                                          for r in rows[-len(a.pipelines):]))
    return pd.concat(rows, ignore_index=True)


def band_part(a) -> pd.DataFrame:
    rows = []
    for ds in a.datasets:
        for removal, over in (("none", {}), ("removed", REMOVAL.get(ds))):
            if over is None:
                continue
            for b, band in BANDS.items():
                data = load(ds, a, band=band, **over)
                for p in a.pipelines:
                    rows.append(evaluate(data, ds, p).assign(dataset=ds, pipeline=p, band=b,
                                                             removal=removal))
                log.info("band | %s | %s | %s | %s", ds, removal, b,
                         " ".join(f"{r.pipeline.iloc[0]} {100 * r.acc.mean():.1f}"
                                  for r in rows[-len(a.pipelines):]))
    return pd.concat(rows, ignore_index=True)


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = []
    for k, g in df.groupby(keys, sort=False):
        lo, hi = mean_ci(g.acc.values)
        out.append(dict(zip(keys, k), n=len(g), acc=g.acc.mean(), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(out)


def tests(time: pd.DataFrame | None, band: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    if time is not None:
        pre = time[(time["filter"] == "causal") & (time.t1 <= 0)]
        for (ds, p), g in pre.groupby(["dataset", "pipeline"]):
            r = above_chance(g.acc.values)
            rows.append(dict(family="pre-cue above chance (causal)", dataset=ds, pipeline=p,
                             what="-0.5-0 s", n=len(g), effect=g.acc.mean() - 0.5, p=r["p"]))
    if band is not None:
        for (ds, b, p), g in band.groupby(["dataset", "band", "pipeline"], sort=False):
            w = g.pivot_table(index="subject_uid", columns="removal", values="acc").dropna()
            if "removed" not in w:
                continue
            t = paired_wilcoxon(w["none"], w["removed"])
            rows.append(dict(family="none vs ocular removal", dataset=ds, pipeline=p, what=b,
                             n=len(w), effect=t["mean_diff"], ci_lo=t["diff_ci"][0],
                             ci_hi=t["diff_ci"][1], p=t["p"]))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for fam, g in t.groupby("family"):
            ph = holm({i: v for i, v in g.p.items()})
            t.loc[g.index, "p_holm"] = [ph[i] for i in g.index]
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="PhysioNet EDF directory")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--pipelines", nargs="+", default=list(PIPES))
    ap.add_argument("--part", choices=["time", "band", "both"], default="both")
    ap.add_argument("--subjects", nargs="+", type=int, help="limit subjects (smoke test)")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import mne
    mne.set_log_level("ERROR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    time = band = None
    if a.part in ("time", "both"):
        time = time_part(a)
        time.to_csv(out / "time.csv", index=False)
        summarize(time, ["dataset", "filter", "pipeline", "t0", "t1"]).to_csv(
            out / "time_summary.csv", index=False)
    if a.part in ("band", "both"):
        band = band_part(a)
        band.to_csv(out / "band.csv", index=False)
        summarize(band, ["dataset", "removal", "pipeline", "band"]).to_csv(
            out / "band_summary.csv", index=False)
    if time is None and (out / "time.csv").exists():
        time = pd.read_csv(out / "time.csv")
    if band is None and (out / "band.csv").exists():
        band = pd.read_csv(out / "band.csv")
    t = tests(time, band)
    t.to_csv(out / "tests.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
