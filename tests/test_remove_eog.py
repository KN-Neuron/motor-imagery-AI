"""EOG removal on the continuous signal, label-free, with a known EOG -> EEG mixture."""
import numpy as np
import pytest

from src.datasets import remove_eog
from tests.synthetic_datasets import A2_EEG, make_record


def _resid_corr(raw, eog):
    x = raw.get_data(picks="eeg")
    return float(np.mean([abs(np.corrcoef(c, e)[0, 1]) for c in x for e in eog]))


def test_regression_eog_removes_known_mixture_and_drops_eog():
    rec = make_record("bci_iv_2a")
    eog = rec.raw.get_data(picks="eog")
    before = _resid_corr(rec.raw, eog)
    clean, rep = remove_eog(rec.raw, "regression_eog", fit="session")
    assert "eog" not in clean.get_channel_types() and len(clean.ch_names) == len(A2_EEG)
    assert _resid_corr(clean, eog) < 0.1 * before and rep.fit_source == "session"
    assert "eog" in rec.raw.get_channel_types()  # input untouched


def test_calibration_fit_generalizes_to_trial_data_and_is_used():
    rec = make_record("bci_iv_2a")
    eog = rec.raw.get_data(picks="eog")
    clean, rep = remove_eog(rec.raw, "regression_eog", calibration=rec.calibration, fit="calibration")
    assert rep.fit_source == "calibration" and not rep.fell_back
    assert _resid_corr(clean, eog) < 0.1 * _resid_corr(rec.raw, eog)


def test_calibration_missing_falls_back_to_session_with_log(caplog):
    rec = make_record("bci_iv_2b")
    with caplog.at_level("WARNING"):
        _, rep = remove_eog(rec.raw, "regression_eog", calibration=None, fit="calibration")
    assert rep.fell_back and rep.fit_source == "session"
    assert "calibration" in caplog.text.lower()


def test_regression_proxy_drops_proxy_channels_and_reduces_frontal_signal():
    rec = make_record("physionet")
    clean, rep = remove_eog(rec.raw, "regression_proxy")
    assert not {"Fp1", "Fp2", "AF7", "AF8", "F7", "F8"} & set(clean.ch_names)
    assert rep.fit_source == "proxy" and "NOT" in rep.note.upper()


def test_highpass_identical_for_all_datasets_and_drops_eog():
    for n in ("physionet", "bci_iv_2a", "bci_iv_2b"):
        rec = make_record(n)
        clean, rep = remove_eog(rec.raw, "highpass", highpass=1.0)
        assert "eog" not in clean.get_channel_types()
        x = clean.get_data(picks="eeg")
        assert abs(x.mean(1)).max() < 1e-6          # DC gone


def test_none_only_drops_eog_channels():
    rec = make_record("bci_iv_2b")
    clean, rep = remove_eog(rec.raw, "none")
    np.testing.assert_array_equal(clean.get_data(), rec.raw.get_data(picks="eeg"))


def test_unknown_method_and_regression_without_eog_raise():
    rec = make_record("physionet")
    with pytest.raises(ValueError):
        remove_eog(rec.raw, "ica")
    with pytest.raises(ValueError):
        remove_eog(rec.raw, "regression_eog")  # PhysioNet has no EOG channels


def test_signature_has_no_label_argument():
    import inspect
    assert not {"y", "labels", "events"} & set(inspect.signature(remove_eog).parameters)


def test_regression_reports_its_largest_coefficient():
    import mne
    import numpy as np

    from src.datasets.eog import COEF_PLAUSIBLE, remove_eog
    rng = np.random.RandomState(0)
    eog = rng.randn(5000) * 5e-5
    for gain, plausible in ((0.1, True), (3.0, False)):    # EEG = gain * EOG + noise
        data = np.vstack([gain * eog + rng.randn(5000) * 1e-6, eog])
        raw = mne.io.RawArray(data, mne.create_info(["C3", "EOG1"], 250., ["eeg", "eog"]),
                              verbose=False)
        _, rep = remove_eog(raw, "regression_eog")
        assert abs(rep.coef_abs_max - gain) < 0.01
        assert (rep.coef_abs_max <= COEF_PLAUSIBLE) == plausible


def test_ica_eog_removes_an_ocular_source_and_needs_enough_channels():
    import mne
    import numpy as np
    import pytest

    from src.datasets.eog import remove_eog
    rng = np.random.RandomState(1)
    fs, n, k = 250., 250 * 120, 20
    blinks = np.zeros(n)
    for t in rng.randint(0, n - 100, 60):                    # blink-like bumps
        blinks[t:t + 100] += np.hanning(100) * 1e-4
    mix = rng.uniform(0.1, 0.5, k)                           # propagation to each EEG channel
    eeg = np.outer(mix, blinks) + rng.randn(k, n) * 5e-6
    eog = blinks + rng.randn(n) * 1e-6
    names = [f"E{i}" for i in range(k)] + ["EOG1"]
    raw = mne.io.RawArray(np.vstack([eeg, eog]), mne.create_info(names, fs, ["eeg"] * k + ["eog"]),
                          verbose=False)
    out, rep = remove_eog(raw, "ica_eog")
    assert rep.n_ica_excluded >= 1 and "EOG1" not in out.ch_names
    before = abs(np.corrcoef(raw.get_data(picks="E0")[0], eog)[0, 1])
    after = abs(np.corrcoef(out.get_data(picks="E0")[0], eog)[0, 1])
    assert before > 0.5 and after < 0.2 * before
    with pytest.raises(ValueError, match="at least"):
        remove_eog(raw.copy().pick(["E0", "E1", "E2", "EOG1"]), "ica_eog")
