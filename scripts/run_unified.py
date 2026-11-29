"""N-LNSO on PhysioNet / BCI IV 2a / 2b through ONE loader (src/datasets). Real data only.

    MNE_DATA=<dir for BNCI files, outside the repo> python scripts/run_unified.py \
        --config configs/unified/bipolar3_highpass.yaml --data-dir ~/documents/datasets/eegmmidb \
        --mode within --pipelines csp_lda ts_lr eegnet --out results/unified/within_bipolar3_highpass

Modes: within (existing run_nlnso per dataset), cross (--train-dataset -> --test-dataset), pooled.
"""
import argparse
import warnings

warnings.filterwarnings("ignore")   # import-time FutureWarnings of braindecode/moabb (montage renames) are noise here
import hashlib
import json
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import DatasetConfig, load_dataset  # noqa: E402
from src.datasets.contract import UnifiedData  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import make_registry  # noqa: E402
from src.eval.stats import bootstrap_ci  # noqa: E402
from src.eval.unified import run_unified  # noqa: E402
from src.logging_ui import banner, effective_source, set_data_source, setup_logging, table  # noqa: E402

os.environ.setdefault("TQDM_DISABLE", "1")   # the old loaders draw progress bars; we log instead
mne.set_log_level("WARNING")
log = logging.getLogger("run_unified")
def cached_load(name: str, ds_cfg: dict, cache_dir: Path, refresh: bool = False) -> UnifiedData:
    key = hashlib.md5(json.dumps([name, ds_cfg], sort_keys=True, default=str).encode()).hexdigest()[:10]
    f = cache_dir / f"{name}_{key}.pkl"
    if f.exists() and not refresh:
        cached = pickle.loads(f.read_bytes())
        if "data_source" in cached.info:
            log.info("[%s] loaded from cache %s (use --refresh to rebuild from raw files)", name, f)
            return cached
        log.warning("[%s] cache %s has no data_source (written before provenance tracking); rebuilding from raw files", name, f)
    data = load_dataset(name, DatasetConfig(**{k: tuple(v) if isinstance(v, list) else v
                                               for k, v in ds_cfg.items()}))
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(data))
    return data


def summarize(per: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in per.groupby(by):
        lo, hi = bootstrap_ci(g.acc.values)
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), n_subjects=len(g),
                         acc=round(g.acc.mean() * 100, 1), ci_lo=round(lo * 100, 1), ci_hi=round(hi * 100, 1)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unified/bipolar3_highpass.yaml")
    ap.add_argument("--data-dir", default=None, help="PhysioNet EDF directory")
    ap.add_argument("--datasets", nargs="+", default=["physionet", "bci_iv_2a", "bci_iv_2b"])
    ap.add_argument("--mode", choices=["within", "cross", "pooled"], default="within")
    ap.add_argument("--train-dataset"), ap.add_argument("--test-dataset")
    ap.add_argument("--pipelines", nargs="+", default=["csp_lda", "ts_lr"])
    ap.add_argument("--montage"), ap.add_argument("--eog")
    ap.add_argument("--n-outer", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=5, help="log EEGNet-style training progress every N epochs (0 = off)")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--refresh", action="store_true", help="ignore the epoch cache and re-read raw files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.config) as fh:
        ds_cfg = dict(yaml.safe_load(fh)["dataset"], data_dir=a.data_dir)
    ds_cfg.update({k: v for k, v in (("montage", a.montage), ("eog", a.eog)) if v})
    out = Path(a.out)
    setup_logging(out)
    t_start = time.time()
    banner(f"N-LNSO | mode={a.mode} | datasets={a.datasets} | pipelines={a.pipelines} | out={out}")
    log.info("config file: %s", a.config)
    for k, v in ds_cfg.items():
        log.info("  dataset.%-18s %s", k, v)
    log.info("  eval: n_outer=%d seeds=%s epochs=%d (EEGNet etc.); BNCI files from MNE_DATA=%s", a.n_outer,
             a.seeds, a.epochs, os.environ.get("MNE_DATA", "(MOABB default)"))
    expected = effective_source("real")
    set_data_source(expected)
    banner("1/3 LOADING DATA (reference -> EOG removal -> montage -> band-pass -> resample -> epochs -> normalize)")
    data = {n: cached_load(n, ds_cfg, Path(a.cache_dir), a.refresh) for n in a.datasets}
    sources = {d.info["data_source"] for d in data.values()}
    actual = sources.pop() if len(sources) == 1 else "unknown"
    if actual != expected:
        log.warning("DATA SOURCE CHANGED: expected %s but the loaded data is %s", expected, actual)
    set_data_source(actual)
    banner("2/3 DATA SUMMARY")
    summary = pd.DataFrame([dict(dataset=n, source=d.info["data_source"], subjects=d.meta.subject_uid.nunique(),
                                 trials=len(d.y), left=int((d.y == 0).sum()), right=int((d.y == 1).sum()),
                                 shape=f"{d.X.shape[1]}x{d.X.shape[2]}", sfreq=d.info["sfreq"],
                                 eog=d.info["eog"]["method"], dropped=str(d.info["rejected"]))
                            for n, d in data.items()])
    table(summary, "Data summary")
    for n, d in data.items():
        log.info("origin [%s]: %s%s", n, (d.info["origins"] or ["-"])[0],
                 f" (+{len(d.info['origins']) - 1} more)" if len(d.info["origins"]) > 1 else "")
    reg = make_registry(epochs=a.epochs, log_every=a.log_every)
    banner("3/3 EVALUATION (subject-wise folds; test subjects never seen in training or model selection)")
    log_ = log.info
    pers, trials = [], []
    for p in a.pipelines:
        if a.mode == "within":
            for n, d in data.items():
                codes, uniq = pd.factorize(d.meta.subject_uid)       # run_nlnso wants int subject ids
                log.info("-> %s on %s: %d subjects, %d trials, %d folds", p, n, len(uniq), len(d.y),
                         min(a.n_outer, len(uniq)))
                t1 = time.time()
                per, tr = run_nlnso(d.X, d.y, codes, reg[p], f"{p}|{n}", n_outer=min(a.n_outer, len(uniq)),
                                    seeds=tuple(a.seeds), log=log_)
                per["dataset"] = tr["dataset"] = n
                log.info("<- %s on %s: mean accuracy %.1f%% over %d subjects (%.0f s)", p, n,
                         100 * per.acc.mean(), len(per), time.time() - t1)
                pers.append(per), trials.append(tr)
        else:
            pooled = UnifiedData(np.concatenate([d.X for d in data.values()]),
                                 np.concatenate([d.y for d in data.values()]),
                                 pd.concat([d.meta for d in data.values()], ignore_index=True),
                                 dict(next(iter(data.values())).info))
            kw = dict(train_dataset=a.train_dataset, test_dataset=a.test_dataset) if a.mode == "cross" else {}
            per, tr = run_unified(pooled, a.mode, reg[p], p, seeds=tuple(a.seeds), n_outer=a.n_outer, log=log_, **kw)
            per["dataset"] = per.subject.str.split(":").str[0]
            tr["dataset"] = tr.subject.str.split(":").str[0]
            pers.append(per), trials.append(tr)
    per, tr = pd.concat(pers, ignore_index=True), pd.concat(trials, ignore_index=True)
    per.to_csv(out / "per_subject.csv", index=False), tr.to_csv(out / "per_trial.csv", index=False)
    per["pipeline"] = per.pipeline.str.split("|").str[0]
    summ = summarize(per, ["pipeline", "dataset"])
    summ.to_csv(out / "summary.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(dict(args=vars(a), dataset_cfg=ds_cfg, data_source=actual,
                                                       info={n: d.info for n, d in data.items()}),
                                                  indent=2, default=str))
    banner("RESULT", subtitle=f"accuracy on unseen subjects, mean over subjects, 95% bootstrap CI | total {time.time() - t_start:.0f} s")
    table(summ, "Accuracy on unseen subjects (%)")
    log.info("files: %s/{per_subject,per_trial,summary}.csv, run_meta.json, run.log", out)


if __name__ == "__main__":
    main()
