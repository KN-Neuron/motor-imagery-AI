"""N-LNSO on PhysioNet / BCI IV 2a / 2b through ONE loader (src/datasets). Real data only.

    MNE_DATA=<dir for BNCI files, outside the repo> python scripts/run_unified.py \
        --config configs/unified/bipolar3_highpass.yaml --data-dir ~/documents/datasets/eegmmidb \
        --mode within --pipelines csp_lda ts_lr eegnet --out results/unified/within_bipolar3_highpass

Modes: within (existing run_nlnso per dataset), cross (--train-dataset -> --test-dataset), pooled,
session (within subject, train sessions -> test sessions, BCI IV competition split; the only mode
whose numbers may be compared with the competition).

Optional config sections (absent = old behaviour):
    dataset_overrides: {physionet: {eog: regression_proxy}}   # per-dataset changes of `dataset`
    evaluation: {session_split: {bci_iv_2a: {train: [T], test: [E]}}}
"""
import argparse
import warnings

warnings.filterwarnings("ignore")   # import-time FutureWarnings of braindecode/moabb (montage renames) are noise here
import hashlib
import json
import logging
import os
import pickle
import re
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
from src.datasets.pipeline import class_counts  # noqa: E402
from src.eval.nlnso import run_nlnso  # noqa: E402
from src.eval.pipelines import make_registry, set_deterministic, shuffled_registry  # noqa: E402
from src.eval.provenance import (  # noqa: E402
    PREPROC_PACKAGES,
    code_hash,
    package_versions,
    portable_paths,
    provenance,
)
from src.eval.resume import cfg_hash, fold_store, run_or_load  # noqa: E402
from src.eval.sessions import parse_session_split, run_cross_session  # noqa: E402
from src.eval.stats import mean_ci  # noqa: E402
from src.eval.unified import run_unified  # noqa: E402
from src.logging_ui import banner, effective_source, set_data_source, setup_logging, table  # noqa: E402

os.environ.setdefault("TQDM_DISABLE", "1")   # the old loaders draw progress bars; we log instead
mne.set_log_level("WARNING")
log = logging.getLogger("run_unified")


def dataset_cfg_for(name: str, base: dict, overrides: dict | None) -> dict:
    """``base`` with the config's ``dataset_overrides[name]`` applied (e.g. eog per dataset)."""
    return dict(base, **((overrides or {}).get(name) or {}))


def cached_load(name: str, ds_cfg: dict, cache_dir: Path, refresh: bool = False) -> UnifiedData:
    # code hash and library versions are part of the key: neither a code change nor an upgrade
    # of mne / moabb / numpy / scipy reuses stale epochs
    key = hashlib.md5(json.dumps([name, ds_cfg, code_hash(), package_versions(PREPROC_PACKAGES)],
                                 sort_keys=True,
                                 default=str).encode()).hexdigest()[:10]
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
    # atomic: parallel runs never read a half-written cache file
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(data))
    os.replace(tmp, f)
    return data


def eog_control_step(datasets, cfgs: dict, session_split: dict, out: Path) -> pd.DataFrame | None:
    """
    Can the class be predicted from the EOG channels ALONE? Within subject, train -> test sessions,
    and cross-subject (leave one subject out; files cross_subject_*.csv), in the band of the EEG
    analysis, on the adapters' raw records (``load_dataset`` has already dropped EOG). Datasets
    without EOG
    channels or without a session split are skipped. Writes OUT/eog_control/*.csv; a group result
    above chance is logged as a warning, since the EEG classifier could then use ocular residue.
    """
    from src.datasets.adapters import get_adapter
    from src.datasets.pipeline import _config
    from src.eval.eog_control import (
        eog_control_verdict,
        has_eog,
        run_eog_control,
        run_eog_control_cross_subject,
    )

    pers, trials, rows = [], [], []
    cpers, ctrials, cross_rows = [], [], []
    for n in datasets:
        if n not in session_split:
            log.info("EOG control: %s has no session split, skipped", n)
            continue
        cfg = _config(cfgs[n])
        records = get_adapter(n)(cfg)
        if cfg.subjects is not None:
            records = [r for r in records if r.subject in set(cfg.subjects)]
        if not has_eog(records):
            log.info("EOG control: %s has no EOG channels, skipped", n)
            continue
        train_s, test_s = session_split[n]
        band = tuple(cfg.band)   # the band of the EEG analysis it is a control for
        per, tr = run_eog_control(records, train_s, test_s, tmin=cfg.tmin, tmax=cfg.tmax, band=band,
                                  classes=cfg.classes)
        cper, ctr = run_eog_control_cross_subject(records, tmin=cfg.tmin, tmax=cfg.tmax, band=band,
                                                  classes=cfg.classes)
        cper["dataset"] = ctr["dataset"] = n
        cper["subject_uid"], ctr["subject_uid"] = cper.subject, ctr.subject
        cv = eog_control_verdict(cper, chance=1.0 / len(cfg.classes))
        log.info("EOG control [%s] cross-subject (LOSO): EOG alone gives %.1f%% "
                 "(range %.1f-%.1f%%), group p=%.3g", n, 100 * cv["mean_acc"], 100 * cv["min_acc"],
                 100 * cv["max_acc"], cv["p_group"])
        cross_rows.append(dict(dataset=n, band=str(band), **cv))
        cpers.append(cper), ctrials.append(ctr)
        per["dataset"] = tr["dataset"] = n
        per["subject_uid"], tr["subject_uid"] = per.subject, tr.subject
        v = eog_control_verdict(per, chance=1.0 / len(cfg.classes))
        rows.append(dict(dataset=n, **v))
        msg = ("EOG control [%s]: EOG alone gives %.1f%% (range %.1f-%.1f%%), group p=%.3g, "
               "%d/%d subjects significant")
        args = (n, 100 * v["mean_acc"], 100 * v["min_acc"], 100 * v["max_acc"], v["p_group"],
                v["n_subjects_significant"], v["n_subjects"])
        if v["leak"]:
            log.warning(msg + " -> the class is predictable from eye signals; report it and check "
                        "that EEG results are not driven by ocular residue", *args)
        else:
            log.info(msg, *args)
        pers.append(per), trials.append(tr)
    if not rows:
        return None
    d = out / "eog_control"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat(pers, ignore_index=True).to_csv(d / "per_subject.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(d / "per_trial.csv", index=False)
    verdict = pd.DataFrame(rows)
    verdict.to_csv(d / "verdict.csv", index=False)
    pd.concat(cpers, ignore_index=True).to_csv(d / "cross_subject_per_subject.csv", index=False)
    pd.concat(ctrials, ignore_index=True).to_csv(d / "cross_subject_per_trial.csv", index=False)
    pd.DataFrame(cross_rows).to_csv(d / "cross_subject_verdict.csv", index=False)
    return verdict


def summarize(per: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in per.groupby(by):
        lo, hi = mean_ci(g.acc.values)
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), n_subjects=len(g),
                         acc=round(g.acc.mean() * 100, 1), ci_lo=round(lo * 100, 1), ci_hi=round(hi * 100, 1)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unified/bipolar3_highpass.yaml")
    ap.add_argument("--data-dir", default=None, help="PhysioNet EDF directory")
    ap.add_argument("--datasets", nargs="+", default=["physionet", "bci_iv_2a", "bci_iv_2b"])
    ap.add_argument("--mode", choices=["within", "cross", "pooled", "session"], default="within")
    ap.add_argument("--train-dataset"), ap.add_argument("--test-dataset")
    ap.add_argument("--pipelines", nargs="+", default=["csp_lda", "ts_lr"])
    ap.add_argument("--montage"), ap.add_argument("--eog")
    ap.add_argument("--n-outer", type=int, default=5, help="outer folds; 0 = leave-one-subject-out")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="validation share: training subjects, or trials in --mode session")
    ap.add_argument("--min-val-subjects", type=int, default=1)
    ap.add_argument("--session-val", choices=["random", "tail"], default="random",
                    help="--mode session: validation = random training trials (old) or the last "
                         "--val-frac of each class in recording order")
    ap.add_argument("--stratify", action="store_true", help="pooled: folds balanced by dataset")
    ap.add_argument("--train-trials-per-subject", type=int, default=None,
                    help="cross-subject modes: cap training trials per subject (class-balanced)")
    ap.add_argument("--device", default=None, help="torch device (cuda, mps, cpu); default: cuda/cpu")
    ap.add_argument("--resume", action="store_true",
                    help="reuse (pipeline, dataset) parts saved in OUT/parts by an earlier run")
    ap.add_argument("--shuffle-train-labels", action="store_true",
                    help="null control: fit every model on permuted training/validation labels "
                         "(test labels untouched); expected accuracy = chance")
    ap.add_argument("--eog-control", action="store_true",
                    help="also check whether EOG alone predicts the class (datasets with EOG and "
                         "a session split); results in OUT/eog_control")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--subjects", type=int, nargs="+", default=None,
                    help="original subject numbers to load in every dataset (smoke runs); "
                         "default: all")
    ap.add_argument("--epochs", type=int, default=50, help="maximum epochs of deep models")
    ap.add_argument("--patience", type=int, default=None,
                    help="early stopping: stop after N epochs without a better validation loss "
                         "(best epoch restored); default: train all epochs")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2 weight decay (Adam) of deep models")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch/cuDNN (reproducible GPU, slower)")
    ap.add_argument("--log-every", type=int, default=5, help="log EEGNet-style training progress every N epochs (0 = off)")
    ap.add_argument("--cache-dir", default="cache/unified")
    ap.add_argument("--refresh", action="store_true", help="ignore the epoch cache and re-read raw files")
    ap.add_argument("--prepare-only", action="store_true",
                    help="load the datasets into the epoch cache and stop (before parallel runs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.config) as fh:
        full_cfg = yaml.safe_load(fh)
    ds_cfg = dict(full_cfg["dataset"], data_dir=a.data_dir)
    ds_cfg.update({k: v for k, v in (("montage", a.montage), ("eog", a.eog)) if v})
    if a.subjects:
        ds_cfg["subjects"] = list(a.subjects)
    overrides = full_cfg.get("dataset_overrides") or {}
    session_split = parse_session_split((full_cfg.get("evaluation") or {}).get("session_split"))
    out = Path(a.out)
    setup_logging(out)
    t_start = time.time()
    banner(f"N-LNSO | mode={a.mode} | datasets={a.datasets} | pipelines={a.pipelines} | out={out}")
    log.info("config file: %s", a.config)
    for k, v in ds_cfg.items():
        log.info("  dataset.%-18s %s", k, v)
    for n, o in overrides.items():
        log.info("  dataset_overrides.%s: %s", n, o)
    log.info("  eval: n_outer=%d seeds=%s epochs=%d (EEGNet etc.); BNCI files from MNE_DATA=%s", a.n_outer,
             a.seeds, a.epochs, os.environ.get("MNE_DATA", "(MOABB default)"))
    expected = effective_source("real")
    set_data_source(expected)
    banner("1/3 LOADING DATA (reference -> EOG removal -> montage -> band-pass -> resample -> epochs -> normalize)")
    cfgs = {n: dataset_cfg_for(n, ds_cfg, overrides) for n in a.datasets}
    data = {n: cached_load(n, cfgs[n], Path(a.cache_dir), a.refresh) for n in a.datasets}
    if a.prepare_only:
        log.info("--prepare-only: %s in the epoch cache %s, stopping", list(data), a.cache_dir)
        return None
    sources = {d.info["data_source"] for d in data.values()}
    actual = sources.pop() if len(sources) == 1 else "unknown"
    if actual != expected:
        log.warning("DATA SOURCE CHANGED: expected %s but the loaded data is %s", expected, actual)
    set_data_source(actual)
    banner("2/3 DATA SUMMARY")
    summary = pd.DataFrame([dict(dataset=n, source=d.info["data_source"], subjects=d.meta.subject_uid.nunique(),
                                 trials=len(d.y), classes=class_counts(d.y, d.info["class_names"]),
                                 shape=f"{d.X.shape[1]}x{d.X.shape[2]}", sfreq=d.info["sfreq"],
                                 eog=d.info["eog"]["method"], dropped=str(d.info["rejected"]))
                            for n, d in data.items()])
    table(summary, "Data summary")
    class_sets = {n: tuple(d.info["class_names"]) for n, d in data.items()}
    if a.mode in ("cross", "pooled") and len(set(class_sets.values())) > 1:
        raise SystemExit(f"--mode {a.mode} needs the same classes in every dataset, got "
                         f"{class_sets}; set `classes` in the config (e.g. the shared left_hand, "
                         "right_hand, feet)")
    for n, d in data.items():
        log.info("origin [%s]: %s%s", n, (d.info["origins"] or ["-"])[0],
                 f" (+{len(d.info['origins']) - 1} more)" if len(d.info["origins"]) > 1 else "")
    eog_verdict = None
    if a.eog_control:
        banner("EOG CONTROL (classifier on EOG channels only, within subject, train -> test "
               "sessions)")
        eog_verdict = eog_control_step(a.datasets, cfgs, session_split, out)
        if eog_verdict is not None:
            table(eog_verdict.round(3), "EOG-only control")
    if a.deterministic:
        set_deterministic()
    reg = make_registry(epochs=a.epochs, log_every=a.log_every, device=a.device,
                        patience=a.patience, weight_decay=a.weight_decay,
                        sfreq=float(next(iter(data.values())).info["sfreq"]))
    if a.shuffle_train_labels:
        log.warning("NULL CONTROL: models are fitted on permuted training labels; "
                    "accuracy should be at chance level")
        reg = shuffled_registry(reg)
    banner("3/3 EVALUATION (subject-wise folds; test subjects never seen in training or model "
           "selection)" if a.mode != "session" else
           "3/3 EVALUATION (within subject: train sessions -> test sessions, test session never in "
           "fit)")
    log_ = log.info
    not_hashed = ("out", "resume", "refresh", "eog_control")
    hashed_args = {k: v for k, v in vars(a).items() if k not in not_hashed}
    run_hash = cfg_hash(dict(args=hashed_args,
                             cfgs=cfgs, overrides=overrides, session_split=session_split,
                             code=code_hash(("src", "scripts/run_unified.py"))))

    def unit(label: str, fn):
        """One (pipeline, dataset) result; --resume loads a finished part instead of rerunning."""
        return run_or_load(out, label, run_hash, fn, log=log_) if a.resume else fn()

    def store(label: str):
        """--resume: finished (fold, seed) units of this part are kept and reused after a crash."""
        return fold_store(out, label, run_hash) if a.resume else None

    def save_history(label: str, hist: list) -> None:
        """Per-epoch curves of deep models -> OUT/history/<label>.csv (merged over --resume runs)."""
        if not hist:
            return
        f = out / "history" / (re.sub(r"[^A-Za-z0-9_.-]", "_", label) + ".csv")
        f.parent.mkdir(parents=True, exist_ok=True)
        df = pd.concat(hist, ignore_index=True)
        if f.exists():
            keys = [c for c in ("pipeline", "fold", "subject", "seed", "epoch") if c in df]
            df = pd.concat([pd.read_csv(f), df], ignore_index=True)
            df = df.drop_duplicates(keys, keep="last")
        df.to_csv(f, index=False)

    def within(p, n, d):
        codes, uniq = pd.factorize(d.meta.subject_uid)       # run_nlnso wants int subject ids
        n_outer = a.n_outer if 0 < a.n_outer < len(uniq) else len(uniq)
        log.info("-> %s on %s: %d subjects, %d trials, %d folds", p, n, len(uniq), len(d.y),
                 n_outer)
        hist = []
        per, tr = run_nlnso(d.X, d.y, codes, reg[p], f"{p}|{n}", n_outer=n_outer,
                            seeds=tuple(a.seeds), val_frac=a.val_frac, min_val=a.min_val_subjects,
                            log=log_, store=store(f"{p}|{n}"), history=hist)
        save_history(f"{p}|{n}", hist)
        # codes are run-local; subject_uid makes runs pairable
        per["subject_uid"], tr["subject_uid"] = uniq[per.subject], uniq[tr.subject]
        return per, tr

    def session(p, n, d):
        train_s, test_s = session_split[n]
        log.info("-> %s on %s: sessions %s -> %s, %d subjects", p, n, list(train_s), list(test_s),
                 d.meta.subject_uid.nunique())
        hist = []
        per, tr = run_cross_session(d, reg[p], f"{p}|{n}", train_s, test_s, seeds=tuple(a.seeds),
                                    val_frac=a.val_frac, val_split=a.session_val, log=log_,
                                    store=store(f"{p}|{n}"), history=hist)
        save_history(f"{p}|{n}", hist)
        per["subject_uid"], tr["subject_uid"] = per.subject, tr.subject
        return per, tr

    pers, trials = [], []
    for p in a.pipelines:
        if a.mode in ("within", "session"):
            for n, d in data.items():
                if a.mode == "session" and n not in session_split:
                    log.warning("%s has no session split (one session per subject); skipped in "
                                "--mode session", n)
                    continue
                t1 = time.time()
                fn = within if a.mode == "within" else session
                per, tr = unit(f"{p}|{n}", lambda: fn(p, n, d))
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
            if a.mode == "pooled":
                kw["stratify"] = a.stratify

            def cross_subject():
                hist = []
                res = run_unified(pooled, a.mode, reg[p], p, seeds=tuple(a.seeds),
                                  n_outer=a.n_outer, val_frac=a.val_frac,
                                  min_val=a.min_val_subjects,
                                  max_train_trials_per_subject=a.train_trials_per_subject, log=log_,
                                  store=store(f"{p}|{a.mode}"), history=hist, **kw)
                save_history(f"{p}|{a.mode}", hist)
                return res
            per, tr = unit(f"{p}|{a.mode}", cross_subject)
            per["dataset"] = per.subject.str.split(":").str[0]
            tr["dataset"] = tr.subject.str.split(":").str[0]
            per["subject_uid"], tr["subject_uid"] = per.subject, tr.subject
            pers.append(per), trials.append(tr)
        # partial results after every pipeline, so an interrupted run keeps what finished
        pd.concat(pers, ignore_index=True).to_csv(out / "per_subject.partial.csv", index=False)
    per, tr = pd.concat(pers, ignore_index=True), pd.concat(trials, ignore_index=True)
    per.to_csv(out / "per_subject.csv", index=False), tr.to_csv(out / "per_trial.csv", index=False)
    (out / "per_subject.partial.csv").unlink(missing_ok=True)
    per["pipeline"] = per.pipeline.str.split("|").str[0]
    summ = summarize(per, ["pipeline", "dataset"])
    summ.to_csv(out / "summary.csv", index=False)
    meta = dict(args=vars(a), dataset_cfg=ds_cfg, data_source=actual, dataset_overrides=overrides,
                dataset_cfgs=cfgs, session_split=session_split if a.mode == "session" else None,
                protocol=a.mode, run_hash=run_hash, provenance=provenance(),
                eog_control=None if eog_verdict is None else eog_verdict.to_dict("records"),
                info={n: d.info for n, d in data.items()})
    meta = portable_paths(json.loads(json.dumps(meta, default=str)))   # no absolute user paths
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    what = ("accuracy on unseen sessions of the same subject" if a.mode == "session"
            else "accuracy on unseen subjects")
    banner("RESULT", subtitle=f"{what}, mean over subjects, 95% bootstrap CI | "
                              f"total {time.time() - t_start:.0f} s")
    table(summ, f"{what[0].upper()}{what[1:]} (%)")
    log.info("files: %s/{per_subject,per_trial,summary}.csv, run_meta.json, run.log", out)


if __name__ == "__main__":
    main()
