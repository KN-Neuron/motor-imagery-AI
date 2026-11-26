"""Low-memory local runs from PhysioNet cache / subject-by-subject EDF loading.

    python scripts/run_local_missing.py --data-dir ~/documents/datasets/eegmmidb

1. Epochs mm_reg_mu_beta_nocue (R03, R07, R11) one subject at a time (tiny RAM),
   runs csp_lda|euclidean_alignment and ts_lr|euclidean_alignment -> results/local/mm_sklearn/
2. Loads cache/epochs_bdf76f4011.npz (mi_reg_mu_beta_nocue), runs eegnet|zscore_subject_channel
   on MPS -> results/local/mi_eegnet/
3. Merges results/local/mi_sklearn/ and results/local/mi_eegnet/ -> results/local/mi_main/per_trial.csv
"""
import argparse
import gc
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import find_edf_files  # noqa: E402
from src.data.normalization import normalize_subject  # noqa: E402
from src.data.preprocessing import epoch_subjects  # noqa: E402
from src.data.subjects import resolve_exclusions  # noqa: E402
from src.eval.data import EVENT_ID, regress_out  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import SklearnPipeline, eegnet  # noqa: E402
from src.utils import set_seeds  # noqa: E402

mne.set_log_level("WARNING")
warnings.filterwarnings("once")


def epoch_subject_by_subject(data_dir: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equivalent to load_raw + epoch_subjects(normalization='none'), without keeping all Raw objects in RAM."""
    dc, pp = cfg["data"], cfg["preprocessing"]
    sfreq = float(dc.get("sfreq", 160.0))
    excl = resolve_exclusions(dc.get("exclude", "none"))
    files = find_edf_files(data_dir, dc["runs"])
    all_X, all_y, all_s = [], [], []
    kept = 0
    for sid in sorted(files):
        if int(sid) in excl:
            continue
        raws = []
        for f in files[sid]:
            r = mne.io.read_raw_edf(f, preload=True, verbose=False)
            if float(r.info["sfreq"]) == sfreq:
                raws.append(r)
        if not raws:
            continue
        raw = raws[0] if len(raws) == 1 else mne.io.concatenate_raws(raws)
        X, y, s, _ = epoch_subjects(
            {sid: raw},
            EVENT_ID,
            channels=pp["channels"],
            low_freq=pp["band"][0],
            high_freq=pp["band"][1],
            tmin=pp["tmin"],
            tmax=pp["tmax"],
            normalization="none",
            label_offset=2,
        )
        all_X.append(X)
        all_y.append(y)
        all_s.append(s)
        kept += 1
        del raws, raw
        if kept % 20 == 0:
            gc.collect()
    print(f"[mm] epoched {kept} subjects sequentially", flush=True)
    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0), np.concatenate(all_s, axis=0)


def run_mm_sklearn(data_dir: Path, out_dir: Path):
    if (out_dir / "per_trial.csv").exists():
        print(f"[mm_sklearn] already exists at {out_dir / 'per_trial.csv'}, skipping", flush=True)
        return
    cfg = yaml.safe_load((ROOT / "configs/mm_reg_mu_beta_nocue.yaml").read_text())
    set_seeds(cfg["seed"])
    pp, ev = cfg["preprocessing"], cfg["eval"]
    X, y, s = epoch_subject_by_subject(data_dir, cfg)
    X, _ = regress_out(X, s, list(pp["channels"]), pp["eog_regress"])
    for sid in np.unique(s):
        X[s == sid] = normalize_subject(X[s == sid], "euclidean_alignment")

    pers, trials = [], []
    for kind in ("csp_lda", "ts_lr"):
        label = f"{kind}|euclidean_alignment"
        per, tr = run_nlnso(
            X, y, s, lambda seed, k=kind: SklearnPipeline(k, seed), label,
            n_outer=ev["n_outer"], seeds=ev["seeds"], val_frac=ev["val_frac"],
            split_seed=cfg["seed"], log=lambda m: print(m, flush=True),
        )
        print(f"[mm] {label}: N={len(per)}, acc={per.acc.mean():.4f}", flush=True)
        pers.append(per)
        trials.append(tr)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(pers).to_csv(out_dir / "per_subject.csv", index=False)
    pd.concat(trials).to_csv(out_dir / "per_trial.csv", index=False)


def run_mi_eegnet(cache_path: Path, out_dir: Path, device: str = "mps"):
    if (out_dir / "per_trial.csv").exists():
        print(f"[mi_eegnet] already exists at {out_dir / 'per_trial.csv'}, skipping", flush=True)
        return
    cfg = yaml.safe_load((ROOT / "configs/mi_reg_mu_beta_nocue.yaml").read_text())
    set_seeds(cfg["seed"])
    pp, ev = cfg["preprocessing"], cfg["eval"]
    z = np.load(cache_path)
    X, y, s = z["X"], z["y"], z["s"]
    X, _ = regress_out(X, s, list(pp["channels"]), pp["eog_regress"])
    for sid in np.unique(s):
        X[s == sid] = normalize_subject(X[s == sid], "zscore_subject_channel")

    label = "eegnet|zscore_subject_channel"
    hist = []
    per, tr = run_nlnso(
        X, y, s, eegnet(False, epochs=ev["epochs"], device=device), label,
        n_outer=ev["n_outer"], seeds=ev["seeds"], val_frac=ev["val_frac"],
        split_seed=cfg["seed"], log=lambda m: print(m, flush=True), history=hist,
    )
    print(f"[mi] {label}: N={len(per)}, acc={per.acc.mean():.4f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    per.to_csv(out_dir / "per_subject.csv", index=False)
    tr.to_csv(out_dir / "per_trial.csv", index=False)
    if hist:
        pd.concat(hist).to_csv(out_dir / "history.csv", index=False)


def merge_mi_main(sklearn_dir: Path, eegnet_dir: Path, out_dir: Path):
    dfs = [
        pd.read_csv(sklearn_dir / "per_trial.csv"),
        pd.read_csv(eegnet_dir / "per_trial.csv"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(dfs, ignore_index=True).to_csv(out_dir / "per_trial.csv", index=False)
    print(f"[merge] wrote {out_dir / 'per_trial.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="~/documents/datasets/eegmmidb")
    ap.add_argument("--cache", default="cache/epochs_bdf76f4011.npz")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    run_mm_sklearn(Path(a.data_dir).expanduser(), ROOT / "results/local/mm_sklearn")
    run_mi_eegnet(ROOT / a.cache, ROOT / "results/local/mi_eegnet", device=a.device)
    merge_mi_main(
        ROOT / "results/local/mi_sklearn",
        ROOT / "results/local/mi_eegnet",
        ROOT / "results/local/mi_main",
    )


if __name__ == "__main__":
    main()
