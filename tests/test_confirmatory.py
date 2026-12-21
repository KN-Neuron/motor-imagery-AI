"""scripts/confirmatory_tests.py on fake runs: planted effects found, Holm over the family."""

import importlib.util
import pathlib

import numpy as np
import pandas as pd


def _script():
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "confirmatory_tests.py"
    spec = importlib.util.spec_from_file_location("confirmatory_tests", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d: pathlib.Path, rows):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "per_subject.csv", index=False)


def _runs(root: pathlib.Path, rng, eog_acc=0.62, reg_drop=0.04):
    bnci = [(ds, f"{ds}:{i:02d}") for ds in ("bci_iv_2a", "bci_iv_2b") for i in range(1, 10)]
    phy = [("physionet", f"physionet:{i:03d}") for i in range(1, 31)]

    def rows(subjects, pipe, base, noise=0.01):
        return [dict(pipeline=f"{pipe}|{ds}", dataset=ds, subject_uid=u,
                     acc=base + rng.normal(0, noise)) for ds, u in subjects]

    _write(root / "eog_control_loso", rows(bnci, "eog_only_lr_loso", eog_acc))
    _write(root / "session_bipolar3_no_eog", rows(bnci, "eegnet", 0.70) + rows(bnci, "ts_lr", 0.6))
    _write(root / "session_bipolar3_regression_eog", rows(bnci, "eegnet", 0.70 - reg_drop))
    # window: PhysioNet loses 10 pp without the first 0.5 s, 2a/2b about 1 pp
    _write(root / "window0_within_physionet", rows(phy, "eegnet", 0.75))
    _write(root / "within_bipolar3_highpass_physionet", rows(phy, "eegnet", 0.65))
    _write(root / "window0_within_bnci", rows(bnci, "eegnet", 0.66))
    _write(root / "within_bipolar3_highpass_bnci", rows(bnci, "eegnet", 0.65))
    hf = []
    for _, u in phy:
        for task, acc in (("left_right", 0.75), ("hands_feet", 0.52)):
            for band in ("0.5-4", "7-30"):
                hf.append(dict(pipeline="heog_lda", task=task, band=band, tmin=0.0, subject_uid=u,
                               acc=acc + rng.normal(0, 0.02)))
    _write(root / "hands_feet_control", hf)


def test_planted_effects_are_confirmed_and_holm_spans_all_six(tmp_path):
    _runs(tmp_path, np.random.default_rng(0))
    res = _script().main(["--root", str(tmp_path), "--out", str(tmp_path / "out")])
    assert list(res.hypothesis) == ["H1", "H1", "H2", "H2", "H3", "H4"]
    assert (res.status == "ok").all() and res.significant.all()
    assert (res.p_holm >= res.p).all() and res.p_holm.max() <= 0.05
    h3 = res[res.hypothesis == "H3"].iloc[0]
    assert abs(h3.effect - 0.09) < 0.02 and h3.ci_lo < h3.effect < h3.ci_hi
    h2 = res[res.hypothesis == "H2"]
    assert np.allclose(h2.effect, 0.04, atol=0.01) and (h2.n == 9).all()
    assert (tmp_path / "out" / "report.md").read_text().count("H1") == 2


def test_null_and_missing_runs(tmp_path):
    _runs(tmp_path, np.random.default_rng(1), eog_acc=0.5, reg_drop=-0.03)
    (tmp_path / "hands_feet_control" / "per_subject.csv").unlink()
    res = _script().run(tmp_path)
    by = res.set_index(["hypothesis", "dataset"])
    assert not by.loc[("H2", "bci_iv_2a"), "significant"]      # regression did not lower accuracy
    assert not res[res.hypothesis == "H1"].significant.any()   # EOG-only at chance
    h4 = by.loc[("H4", "physionet")]
    assert h4.status == "missing" and np.isnan(h4.p_holm)      # reported, not in the Holm family
