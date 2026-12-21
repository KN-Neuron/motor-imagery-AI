"""Channel montages and reference. Canonical channel names are 10-10 style ('FC3', 'Cz', 'Fp1')."""

from __future__ import annotations

import mne

COMMON22 = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
BIPOLAR3_NAMES = ["C3-bip", "Cz-bip", "C4-bip"]
BIPOLAR3_PAIRS = [("FC3", "CP3"), ("FCz", "CPz"), ("FC4", "CP4")]  # (anode, cathode) for physionet / 2a
BIPOLAR3_NOTE = ("bipolar3 is an APPROXIMATION: bci_iv_2b records C3, Cz, C4 natively as bipolar "
                 "channels (electrode spacing differed between subjects); physionet and bci_iv_2a get "
                 "FC3-CP3, FCz-CPz, FC4-CP4 derived from monopolar channels.")


def apply_reference(raw: mne.io.BaseRaw, reference: str, montage: str, dataset: str) -> mne.io.BaseRaw:
    """
    ``native``: return a copy unchanged. ``car``: common average over EEG channels (EOG untouched);
    ValueError when it makes no sense (montage ``bipolar3``, or dataset ``bci_iv_2b`` whose EEG is
    bipolar already). Unknown reference: ValueError.
    """
    if reference not in ("native", "car"):
        raise ValueError(f"unknown reference {reference!r}")
    if reference == "native":
        return raw.copy()
    if montage == "bipolar3" or dataset == "bci_iv_2b":
        raise ValueError(f"car reference is meaningless for montage={montage!r}, dataset={dataset!r}")
    return raw.copy().set_eeg_reference("average", ch_type="eeg")


def _require(raw: mne.io.BaseRaw, channels: list[str]) -> None:
    missing = [c for c in channels if c not in raw.ch_names]
    if missing:
        raise KeyError(missing)


def select_montage(raw: mne.io.BaseRaw, montage: str, dataset: str) -> tuple[mne.io.BaseRaw, str]:
    """
    Return (raw with exactly the montage channels, note). EOG must already be removed.
    ``common22``: COMMON22 in this order (physionet, bci_iv_2a only; bci_iv_2b -> ValueError).
    ``bipolar3``: channels named BIPOLAR3_NAMES; bci_iv_2b: native C3, Cz, C4 renamed; others:
    mne.set_bipolar_reference from BIPOLAR3_PAIRS. ``all``: every EEG channel unchanged (not 2b);
    channel sets differ between datasets, so not for pooling.
    A missing channel raises KeyError (never zero-filled). The note carries BIPOLAR3_NOTE for bipolar3.
    """
    if montage == "common22":
        if dataset == "bci_iv_2b":
            raise ValueError("common22 is not available for dataset 'bci_iv_2b'")
        _require(raw, COMMON22)
        return raw.copy().pick(COMMON22), ""
    if montage == "bipolar3":
        if dataset == "bci_iv_2b":
            native = ["C3", "Cz", "C4"]
            _require(raw, native)
            out = raw.copy().pick(native)
            out.rename_channels(dict(zip(native, BIPOLAR3_NAMES)))
            return out, BIPOLAR3_NOTE
        anodes = [a for a, _ in BIPOLAR3_PAIRS]
        cathodes = [c for _, c in BIPOLAR3_PAIRS]
        _require(raw, anodes + cathodes)
        out = mne.set_bipolar_reference(raw, anodes, cathodes, ch_name=BIPOLAR3_NAMES,
                                       drop_refs=True, copy=True)
        return out.pick(BIPOLAR3_NAMES), BIPOLAR3_NOTE
    if montage == "all":
        if dataset == "bci_iv_2b":     # 3 native bipolar channels: use bipolar3
            raise ValueError("'all' montage is not available for dataset 'bci_iv_2b'")
        return raw.copy(), ""
    raise ValueError(f"unknown montage {montage!r}")
