"""Split generators over ``subject_uid`` for within-dataset, cross-dataset and pooled evaluation."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from src.eval.nlnso import nlnso_splits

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
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")

    if mode == "within":
        if dataset is None:
            raise ValueError("within mode requires dataset")
        uids = meta.loc[meta["dataset"] == dataset, "subject_uid"].unique()
        yield from nlnso_splits(uids, n_outer, val_frac, seed)

    elif mode == "cross":
        if train_dataset is None or test_dataset is None:
            raise ValueError("cross mode requires train_dataset and test_dataset")
        train_uids = np.array(sorted(set(meta.loc[meta["dataset"] == train_dataset, "subject_uid"])))
        test_uids = np.array(sorted(set(meta.loc[meta["dataset"] == test_dataset, "subject_uid"])))
        perm = np.random.RandomState(seed).permutation(train_uids)
        n_val = max(1, int(round(len(perm) * val_frac)))
        yield 0, np.sort(perm[n_val:]), np.sort(perm[:n_val]), np.sort(test_uids)

    else:  # pooled
        uids = meta["subject_uid"].unique()
        yield from nlnso_splits(uids, n_outer, val_frac, seed)
