"""EOG removal on continuous Raw (see contract.remove_eog for the semantics)."""

from __future__ import annotations

import logging

import mne
import numpy as np

from src.datasets.contract import EOG_METHODS, PROXY_CHANNELS, EogReport

logger = logging.getLogger(__name__)
COEF_PLAUSIBLE = 1.0   # see EogReport.coef_abs_max


def _names(raw: mne.io.BaseRaw, ctype: str) -> list[str]:
    return [ch for ch, t in zip(raw.ch_names, raw.get_channel_types()) if t == ctype]


def _drop(raw: mne.io.BaseRaw, names: list[str]) -> None:
    if names:
        raw.drop_channels(list(names))


def _ensure_reference(raw: mne.io.BaseRaw) -> None:
    """EOGRegression refuses data without a reference; mark it applied without changing data."""
    from mne.preprocessing._regress import _needs_eeg_average_ref_proj
    if _needs_eeg_average_ref_proj(raw.info):
        raw.set_eeg_reference([], verbose=False)


def _regression_eog(raw: mne.io.BaseRaw, calibration: mne.io.BaseRaw | None, fit: str,
                    eog: list[str], fit_highpass: float | None = None,
                    ) -> tuple[mne.io.BaseRaw, EogReport]:
    if not eog:
        raise ValueError("regression_eog requires EOG channels; none are present in the raw.")

    fell_back = False
    if fit == "calibration" and calibration is not None:
        fit_raw, source = calibration.copy(), "calibration"
    else:
        fit_raw, source = raw.copy(), "session"
        if fit == "calibration":
            fell_back = True
            logger.warning(
                "EOG calibration was requested for regression_eog but none is available; "
                "falling back to fitting on the session raw."
            )

    if fit_highpass is not None:   # coefficients from the signal above drifts and DC offsets
        fit_raw.load_data().filter(fit_highpass, None, picks=["eeg", "eog"], verbose=False)
    _ensure_reference(fit_raw)
    reg = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(fit_raw)
    coef_max = float(np.abs(reg.coef_).max())
    if coef_max > COEF_PLAUSIBLE:
        logger.warning("EOG regression coefficient %.2f > %.1f: not ocular propagation; the fit "
                       "follows other signals shared by EEG and EOG channels",
                       coef_max, COEF_PLAUSIBLE)
    out = raw.copy()
    _ensure_reference(out)
    out = reg.apply(out, copy=False)
    report = EogReport(method="regression_eog", fit_source=source, fell_back=fell_back,
                       n_fit_samples=int(fit_raw.n_times), dropped=tuple(eog),
                       note="" if fit_highpass is None else f"fitted above {fit_highpass} Hz",
                       coef_abs_max=coef_max)
    _drop(out, _names(out, "eog"))
    return out, report


def _regression_proxy(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, EogReport]:
    proxy = [ch for ch in PROXY_CHANNELS if ch in raw.ch_names]
    out = raw.copy()
    eeg = [ch for ch, t in zip(out.ch_names, out.get_channel_types())
           if t == "eeg" and ch not in proxy]

    if proxy and eeg:
        design = out.get_data(picks=proxy)
        design = (design - design.mean(axis=1, keepdims=True)).T
        for ch in eeg:
            def _regress(arr: np.ndarray) -> np.ndarray:
                coef = np.linalg.lstsq(design, arr - arr.mean(), rcond=None)[0]
                return arr - design @ coef
            out.apply_function(_regress, picks=[ch], verbose=False)

    dropped = tuple(proxy) + tuple(_names(out, "eog"))
    note = ("Proxy regression is NOT equivalent to EOG regression: the proxy channels "
            "contain brain signal, so their projection removes neural activity as well.")
    report = EogReport(method="regression_proxy", fit_source="proxy",
                       n_fit_samples=int(out.n_times), dropped=dropped, note=note)
    _drop(out, list(dropped))
    return out, report


def _highpass(raw: mne.io.BaseRaw, highpass: float) -> tuple[mne.io.BaseRaw, EogReport]:
    out = raw.copy()
    out.filter(l_freq=highpass, h_freq=None, picks="eeg", verbose=False)
    dropped = tuple(_names(out, "eog"))
    report = EogReport(method="highpass", fit_source=None,
                       n_fit_samples=int(out.n_times), dropped=dropped)
    _drop(out, list(dropped))
    return out, report


def _none(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, EogReport]:
    dropped = tuple(_names(raw, "eog"))
    out = raw.copy()
    _drop(out, list(dropped))
    report = EogReport(method="none", fit_source=None,
                       n_fit_samples=int(out.n_times), dropped=dropped)
    return out, report


def remove_eog(raw: mne.io.BaseRaw, method: str, *, calibration: mne.io.BaseRaw | None = None,
               fit: str = "session", highpass: float = 1.0,
               fit_highpass: float | None = None) -> tuple[mne.io.BaseRaw, EogReport]:
    if method not in EOG_METHODS:
        raise ValueError(f"Unknown EOG method {method!r}; expected one of {EOG_METHODS}.")

    eog = _names(raw, "eog")
    if method == "regression_eog":
        return _regression_eog(raw, calibration, fit, eog, fit_highpass)
    if method == "regression_proxy":
        return _regression_proxy(raw)
    if method == "highpass":
        return _highpass(raw, highpass)
    return _none(raw)
