"""Quality check of the EOG regression: largest |coefficient| per (subject, session) and dataset.

    MNE_DATA=~/data/mne python scripts/eog_regression_qc.py --out results/eog_regression_qc

The regression is fitted exactly as in the pipeline (``remove_eog``, adapters' raw records, fit on
the calibration block where it exists, else on the session). A coefficient above
``COEF_PLAUSIBLE`` (1.0) means an EEG channel would carry more of the eye signal than the electrode
at the eye: the fit then follows signals shared by EEG and EOG channels other than ocular
propagation, and the regression must not be read as ocular correction for that record.
Writes coefficients.csv (one row per record) and summary.csv (per dataset).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import mne
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import DatasetConfig  # noqa: E402
from src.datasets.adapters import get_adapter  # noqa: E402
from src.datasets.dreyer import DREYER_FLAGGED, N_SUBJECTS  # noqa: E402
from src.datasets.eog import COEF_PLAUSIBLE, remove_eog  # noqa: E402

DEFAULT = {"bci_iv_2a": None, "bci_iv_2b": None,
           "dreyer2023": tuple(s for s in range(1, N_SUBJECTS + 1) if s not in DREYER_FLAGGED)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    mne.set_log_level("ERROR")
    rows = []
    for ds in a.datasets:
        for rec in get_adapter(ds)(DatasetConfig(subjects=DEFAULT.get(ds))):
            _, rep = remove_eog(rec.raw, "regression_eog", calibration=rec.calibration,
                                fit="calibration")
            rows.append(dict(dataset=ds, subject=rec.subject, session=rec.session,
                             fit_source=rep.fit_source, coef_abs_max=rep.coef_abs_max))
    df = pd.DataFrame(rows)
    df["implausible"] = df.coef_abs_max > COEF_PLAUSIBLE
    summ = df.groupby("dataset").agg(
        n_records=("coef_abs_max", "size"), median=("coef_abs_max", "median"),
        q90=("coef_abs_max", lambda x: x.quantile(0.9)), max=("coef_abs_max", "max"),
        n_implausible=("implausible", "sum"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "coefficients.csv", index=False)
    summ.to_csv(out / "summary.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
