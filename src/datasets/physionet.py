"""PhysioNet EEGMMIDB adapter: keeps the old loader (src/data/loading.py, subjects.py)."""

from __future__ import annotations

from src.datasets.contract import DatasetConfig, RawRecord


def load_physionet(cfg: DatasetConfig) -> list[RawRecord]:
    raise NotImplementedError
