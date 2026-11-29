"""EOG removal on continuous Raw (see contract.remove_eog for the semantics)."""

from __future__ import annotations

import mne

from src.datasets.contract import EogReport


def remove_eog(raw: mne.io.BaseRaw, method: str, *, calibration: mne.io.BaseRaw | None = None,
               fit: str = "session", highpass: float = 1.0) -> tuple[mne.io.BaseRaw, EogReport]:
    raise NotImplementedError
