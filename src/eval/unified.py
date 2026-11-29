"""Split generators over ``subject_uid`` for within-dataset, cross-dataset and pooled evaluation."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

MODES = ("within", "cross", "pooled")


def unified_splits(meta: pd.DataFrame, mode: str, *, dataset: str | None = None,
                   train_dataset: str | None = None, test_dataset: str | None = None,
                   n_outer: int = 5, val_frac: float = 0.15, seed: int = 0
                   ) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Yield (fold, train_uids, val_uids, test_uids), pairwise disjoint, grouped by ``subject_uid``.
    ``within``: N-LNSO inside ``dataset``; ``cross``: one fold, train/val from ``train_dataset``,
    test = all subjects of ``test_dataset``; ``pooled``: N-LNSO over all subjects of all datasets.
    """
    raise NotImplementedError
