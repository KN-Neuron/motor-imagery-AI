"""Ocular-leakage control: classify left/right from the EOG channels ONLY (BCI IV 2a / 2b).

    MNE_DATA=<dir with BNCI files> python scripts/run_eog_control.py \
        --out results/unified/eog_control

Within subject, competition session split (2a T -> E, 2b 1-3 -> 4-5). Writes per_subject.csv,
per_trial.csv, summary.csv and run_meta.json in the same format as run_unified.py, so
compare_unified.py can put it next to the EEG results. Reproduces docs/datasets.md (EOG-only row).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import mne
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import DatasetConfig  # noqa: E402
from src.datasets.adapters import get_adapter  # noqa: E402
from src.eval.eog_control import run_eog_control, run_eog_control_cross_subject  # noqa: E402
from src.eval.provenance import portable_paths, provenance  # noqa: E402
from src.eval.sessions import SESSION_SPLITS  # noqa: E402
from src.eval.stats import mean_ci  # noqa: E402

mne.set_log_level("WARNING")
log = logging.getLogger("run_eog_control")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["bci_iv_2a", "bci_iv_2b"])
    ap.add_argument("--subjects", type=int, nargs="+", default=None)
    ap.add_argument("--tmin", type=float, default=0.5)
    ap.add_argument("--tmax", type=float, default=4.0)
    ap.add_argument("--band", type=float, nargs=2, default=(0.5, 30.0))
    ap.add_argument("--eog-derivation", default="native", choices=["native", "bipolar"],
                    help="bipolar: VEOG/HEOG without the shared reference (if the dataset has it)")
    ap.add_argument("--causal", action="store_true",
                    help="minimum-phase band-pass: no information flows backwards in time")
    ap.add_argument("--cross-subject", action="store_true",
                    help="leave one subject out instead of train -> test sessions")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pers, trials, rows, sources = [], [], [], set()
    for n in a.datasets:
        train_s, test_s = SESSION_SPLITS[n]
        cfg = DatasetConfig(subjects=tuple(a.subjects) if a.subjects else None,
                            keep_boundaries=True,   # same trials as the unified configs
                            eog_derivation=a.eog_derivation)
        records = get_adapter(n)(cfg)
        if a.subjects:
            records = [r for r in records if r.subject in set(a.subjects)]
        sources |= {r.source for r in records}
        if a.cross_subject:
            per, tr = run_eog_control_cross_subject(
                records, tmin=a.tmin, tmax=a.tmax, band=tuple(a.band),
                phase="minimum" if a.causal else "zero")
        else:
            per, tr = run_eog_control(
                records, train_s, test_s, tmin=a.tmin, tmax=a.tmax, band=tuple(a.band),
                phase="minimum" if a.causal else "zero",
            )
        per["dataset"] = tr["dataset"] = n
        per["subject_uid"], tr["subject_uid"] = per.subject, tr.subject
        lo, hi = mean_ci(per.acc.values)
        rows.append(
            dict(
                pipeline="eog_only_lr_loso" if a.cross_subject else "eog_only_lr",
                dataset=n,
                n_subjects=len(per),
                acc=round(per.acc.mean() * 100, 1),
                ci_lo=round(lo * 100, 1),
                ci_hi=round(hi * 100, 1),
                min=round(per.acc.min() * 100, 1),
                max=round(per.acc.max() * 100, 1),
            )
        )
        log.info(
            "%s: EOG-only accuracy %.1f%% (%d subjects, range %.1f-%.1f%%)",
            n,
            100 * per.acc.mean(),
            len(per),
            100 * per.acc.min(),
            100 * per.acc.max(),
        )
        pers.append(per), trials.append(tr)
    pd.concat(pers, ignore_index=True).to_csv(out / "per_subject.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(out / "per_trial.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    (out / "run_meta.json").write_text(
        json.dumps(
            portable_paths(json.loads(json.dumps(dict(
                args=vars(a),
                # cross-subject LOSO inside one dataset is the "within" protocol of run_unified.py
                protocol="within" if a.cross_subject else "session",
                datasets=a.datasets,
                data_source=sorted(sources),
                session_split={n: SESSION_SPLITS[n] for n in a.datasets},
                provenance=provenance(),
            ), default=str))),
            indent=2,
        )
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
