"""CSP+LDA and TS+LR on an already cached epochs file (low memory: no EDF loading).

    python scripts/run_sklearn_from_cache.py --cache cache/epochs_<hash>.npz \
        --config configs/mi_reg_mu_beta_nocue.yaml --out results/local/mi_sklearn

The cache must come from a run of the same config (unnormalized epochs, all configured channels).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.normalization import normalize_subject  # noqa: E402
from src.eval.data import regress_out  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import SklearnPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    pp, ev = cfg["preprocessing"], cfg["eval"]
    z = np.load(a.cache)
    X, y, s = z["X"], z["y"], z["s"]
    if X.shape[1] != len(pp["channels"]):
        raise ValueError(f"cache has {X.shape[1]} channels, config {len(pp['channels'])}")
    X, _ = regress_out(X, s, list(pp["channels"]), pp["eog_regress"])
    for sid in np.unique(s):
        X[s == sid] = normalize_subject(X[s == sid], "euclidean_alignment")
    trials = []
    for kind in ("csp_lda", "ts_lr"):
        label = f"{kind}|euclidean_alignment"
        per, tr = run_nlnso(X, y, s, lambda seed: SklearnPipeline(kind, seed), label, n_outer=ev["n_outer"],
                            seeds=ev["seeds"], val_frac=ev["val_frac"], split_seed=cfg["seed"])
        print(f"{label}: N = {len(per)}, accuracy {per.acc.mean():.4f}", flush=True)
        trials.append(tr)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(trials).to_csv(out / "per_trial.csv", index=False)


if __name__ == "__main__":
    main()
