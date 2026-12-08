"""One pipeline for PhysioNet EEGMMIDB, BCI IV 2a and BCI IV 2b (see docs/datasets.md)."""

from src.datasets.contract import (
    DatasetConfig,
    EogReport,
    RawRecord,
    UnifiedData,
    load_dataset,
    register_adapter,
    remove_eog,
)

__all__ = ["DatasetConfig", "EogReport", "RawRecord", "UnifiedData", "load_dataset",
           "register_adapter", "remove_eog"]
