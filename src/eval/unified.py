"""Split generators over ``subject_uid`` for within-dataset, cross-dataset and pooled evaluation."""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd

from src.datasets.contract import UnifiedData
from src.eval.nlnso import aggregate_trials, collect_history, nlnso_splits, predicted_labels

MODES = ("within", "cross", "pooled")


def stratified_subject_splits(uids, groups, n_outer: int = 5, val_frac: float = 0.15,
                              seed: int = 0, min_val: int = 1,
                              ) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """
    N-LNSO with every outer fold and every validation set stratified by ``groups`` (the dataset).
    Subjects of each group are shuffled and dealt round-robin to the folds, so each fold holds
    ``len(group) / n_outer`` subjects of each group (+-1). Validation subjects are drawn per group
    in proportion to ``val_frac`` (at least one per group that has two or more training subjects),
    topped up from the largest groups to reach ``min_val``.
    """
    uids, groups = np.asarray(uids), np.asarray(groups)
    group_of = dict(zip(uids, groups))
    uniq = np.array(sorted(set(uids)))
    rng = np.random.RandomState(seed)
    assign, offset = {}, 0
    for g in sorted(set(group_of[u] for u in uniq)):
        members = rng.permutation([u for u in uniq if group_of[u] == g])
        for i, u in enumerate(members):
            assign[u] = (offset + i) % n_outer
        offset += len(members)
    for k in range(n_outer):
        test = np.array(sorted(u for u in uniq if assign[u] == k))
        if not len(test):
            continue
        inner_rng = np.random.RandomState(seed + 1000 + k)
        val, train = [], []
        by_group = {}
        for u in uniq:
            if assign[u] != k:
                by_group.setdefault(group_of[u], []).append(u)
        pools = {g: list(inner_rng.permutation(m)) for g, m in sorted(by_group.items())}
        for g, m in pools.items():
            n_val = max(1, int(round(len(m) * val_frac))) if len(m) >= 2 else 0
            val += m[:n_val]
            pools[g] = m[n_val:]
        while len(val) < min_val:
            g = max(pools, key=lambda g: len(pools[g]))
            if len(pools[g]) < 2:
                raise ValueError(f"cannot reach {min_val} validation subjects in fold {k}")
            val.append(pools[g].pop(0))
        for m in pools.values():
            train += m
        yield k, np.sort(np.array(train)), np.sort(np.array(val)), test


def unified_splits(meta: pd.DataFrame, mode: str, *, dataset: str | None = None,
                   train_dataset: str | None = None, test_dataset: str | None = None,
                   n_outer: int = 5, val_frac: float = 0.15, seed: int = 0, min_val: int = 1,
                   stratify: bool = False,
                   ) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Yield (fold, train_uids, val_uids, test_uids), pairwise disjoint, grouped by ``subject_uid``.
    ``within``: N-LNSO inside ``dataset``; ``cross``: one fold, train/val from ``train_dataset``,
    test = all subjects of ``test_dataset``; ``pooled``: N-LNSO over all subjects of all datasets
    (``stratify=True``: folds and validation sets balanced by dataset). ``n_outer=0`` = LOSO.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")

    if mode == "within":
        if dataset is None:
            raise ValueError("within mode requires dataset")
        uids = meta.loc[meta["dataset"] == dataset, "subject_uid"].unique()
        yield from nlnso_splits(uids, n_outer, val_frac, seed, min_val)

    elif mode == "cross":
        if train_dataset is None or test_dataset is None:
            raise ValueError("cross mode requires train_dataset and test_dataset")
        train_uids = np.array(sorted(set(meta.loc[meta["dataset"] == train_dataset, "subject_uid"])))
        test_uids = np.array(sorted(set(meta.loc[meta["dataset"] == test_dataset, "subject_uid"])))
        perm = np.random.RandomState(seed).permutation(train_uids)
        n_val = max(min_val, int(round(len(perm) * val_frac)))
        yield 0, np.sort(perm[n_val:]), np.sort(perm[:n_val]), np.sort(test_uids)

    elif stratify:
        first = meta.drop_duplicates("subject_uid")
        n = n_outer if 0 < n_outer < len(first) else len(first)
        yield from stratified_subject_splits(first["subject_uid"].to_numpy(),
                                             first["dataset"].to_numpy(), n, val_frac, seed, min_val)

    else:  # pooled
        uids = meta["subject_uid"].unique()
        yield from nlnso_splits(uids, n_outer, val_frac, seed, min_val)


def cap_trials_per_subject(uid: np.ndarray, y: np.ndarray, mask: np.ndarray, n_max: int | None,
                           seed: int = 0) -> np.ndarray:
    """
    Subset of ``mask`` with at most ``n_max`` trials per subject, class-balanced where possible
    (``n_max // 2`` per class, the remainder from the larger class). Used so that datasets with many
    trials per subject (BCI IV 2b) do not dominate pooled training. ``None`` returns ``mask``.
    """
    if n_max is None:
        return mask
    rng = np.random.RandomState(seed)
    keep = np.zeros_like(mask)
    for u in np.unique(uid[mask]):
        idx = np.flatnonzero(mask & (uid == u))
        if len(idx) <= n_max:
            keep[idx] = True
            continue
        per_class = {c: rng.permutation(idx[y[idx] == c]) for c in np.unique(y[idx])}
        quota = n_max // len(per_class)
        chosen = [v[:quota] for v in per_class.values()]
        left = np.concatenate([v[quota:] for v in per_class.values()])
        chosen.append(rng.permutation(left)[:n_max - sum(map(len, chosen))])
        keep[np.concatenate(chosen)] = True
    return keep


def run_unified(data: UnifiedData, mode: str, make_pipeline: Callable[[int], object], name: str, *,
                seeds=(0,), log: Callable[[str], None] | None = None,
                max_train_trials_per_subject: int | None = None, store=None,
                history: list | None = None,
                **split_kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Train/evaluate over ``unified_splits``. Pipelines have ``fit(X_tr, y_tr, X_val, y_val)`` and
    ``predict_proba(X)``. Only training and validation uids enter ``fit``; test uids are used once
    for prediction. Returns (per_subject_df, per_trial_df) with ``subject`` = subject_uid.
    ``max_train_trials_per_subject`` caps training (not validation, not test) trials per subject.
    ``store``: optional FoldStore with finished (fold, seed) units (see ``run_nlnso``).
    """
    uid = data.meta["subject_uid"].to_numpy()
    rows = []
    for fold, tr, va, te in unified_splits(data.meta, mode, **split_kw):
        m_tr, m_va, m_te = (np.isin(uid, g) for g in (tr, va, te))
        for seed in seeds:
            key = f"fold{fold}_seed{seed}"
            cached = store.get(key) if store is not None else None
            if cached is not None:
                rows.extend(cached)
                if log:
                    log(f"[{name}] {mode} fold {fold} seed {seed}: loaded from checkpoint")
                continue
            m_fit = cap_trials_per_subject(uid, data.y, m_tr, max_train_trials_per_subject, seed)
            pipe = make_pipeline(seed)
            pipe.fit(data.X[m_fit], data.y[m_fit], data.X[m_va], data.y[m_va])
            if history is not None:   # per-epoch curves of deep models (training diagnostics)
                collect_history(history, pipe, pipeline=name, fold=fold, seed=seed)
            proba = pipe.predict_proba(data.X[m_te])
            if log:
                log(f"[{name}] {mode} fold {fold} seed {seed}: "
                    f"train {len(tr)} ({int(m_fit.sum())} trials), "
                    f"val {len(va)}, test {len(te)} subjects")
            pred = predicted_labels(pipe, proba)
            unit = [(name, u, fold, seed, int(yt), int(p), float(pr))
                    for u, yt, p, pr in zip(uid[m_te], data.y[m_te], pred, proba[:, -1])]
            rows.extend(unit)
            if store is not None:
                store.put_model(key, pipe, proba, y=data.y[m_te], subject_uid=uid[m_te])
                store.put(key, unit)
    return aggregate_trials(rows)
