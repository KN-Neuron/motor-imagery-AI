"""
Within-subject, cross-session evaluation: train on a subject's earlier sessions, test on later ones.

This is the protocol of BCI Competition IV (2a: train session T, test E; 2b: sessions 1-3 -> 4-5),
so only results from here may be put next to competition or within-session benchmark numbers.
Cross-subject results (``src/eval/unified.py``) answer a different question.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.datasets.contract import UnifiedData
from src.eval.nlnso import aggregate_trials, collect_history, predicted_labels

# competition split; the dataset name keys a protocol definition here, not a preprocessing branch
SESSION_SPLITS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "bci_iv_2a": (("T",), ("E",)),
    "bci_iv_2b": (("1", "2", "3"), ("4", "5")),
    "dreyer2023": (("acquisition",), ("online",)),   # calibration runs 1-2 -> online runs 3-6
}


def parse_session_split(spec: dict | None) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """``{dataset: {train: [...], test: [...]}}`` from a config; others from ``SESSION_SPLITS``."""
    out = dict(SESSION_SPLITS)
    for name, s in (spec or {}).items():
        out[name] = (tuple(map(str, s["train"])), tuple(map(str, s["test"])))
    return out


def stratified_holdout(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Boolean mask of a class-stratified random ``frac`` of the trials (at least one per class)."""
    rng = np.random.RandomState(seed)
    mask = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        mask[idx[: max(1, int(round(len(idx) * frac)))]] = True
    return mask


def tail_holdout(y: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask of the last ``frac`` of each class's trials in recording order (at least one).
    Validation is then one block at the end of the training data, not trials interleaved in time
    with the fitted ones, whose neighbours make the validation loss optimistic (F9 of
    docs/paper/AUDIT.md). Recording order = data order (adapters keep sessions, runs and trials in
    order); a run-sized block would be 40% of 2b, where each session is one run."""
    mask = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        mask[idx[len(idx) - max(1, int(round(len(idx) * frac))):]] = True
    return mask


def run_cross_session(
    data: UnifiedData,
    make_pipeline: Callable[[int], object],
    name: str,
    train_sessions,
    test_sessions,
    *,
    seeds=(0,),
    val_frac: float = 0.2,
    val_split: str = "random",
    log: Callable[[str], None] | None = None,
    store=None,
    history: list | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per subject: fit on ``train_sessions``, predict ``test_sessions`` once. Pipelines that select a
    checkpoint on validation data (``uses_val`` True, the default for unknown pipelines) get a
    class-stratified ``val_frac`` of the TRAINING sessions as validation; the others are fitted on
    all training trials. ``val_split="tail"`` takes the last ``val_frac`` of each class in recording
    order instead (one block at the end of the training sessions). Test-session trials never
    enter ``fit``. Subjects without both kinds of session are skipped with a log line. Returns
    (per_subject_df, per_trial_df) with ``subject`` = subject_uid.
    """
    uid, session = data.meta["subject_uid"].to_numpy(), data.meta["session"].astype(str).to_numpy()
    train_sessions, test_sessions = set(map(str, train_sessions)), set(map(str, test_sessions))
    if train_sessions & test_sessions:
        raise ValueError(
            f"train and test sessions overlap: {sorted(train_sessions & test_sessions)}"
        )
    if val_split not in ("random", "tail"):
        raise ValueError(f"val_split must be 'random' or 'tail', got {val_split!r}")
    rows, keys = [], []   # keys: (session, trial) of every row, for trial-level pairing
    trial_id = (data.meta["trial"].to_numpy(dtype=int) if "trial" in data.meta
                else np.arange(len(data.y)))
    for u in pd.unique(uid):
        m_tr = (uid == u) & np.isin(session, list(train_sessions))
        m_te = (uid == u) & np.isin(session, list(test_sessions))
        if not m_tr.any() or not m_te.any():
            if log:
                log(
                    f"[{name}] {u}: no train ({sorted(train_sessions)}) "
                    f"or test ({sorted(test_sessions)}) "
                    f"session, skipped"
                )
            continue
        idx_tr = np.flatnonzero(m_tr)
        te_keys = list(zip(session[m_te], trial_id[m_te]))
        for seed in seeds:
            key = f"{u}_seed{seed}"
            cached = store.get(key) if store is not None else None
            if cached is not None:   # finished earlier (store: src.eval.resume.FoldStore)
                rows.extend(cached)
                keys.extend(te_keys)
                continue
            pipe = make_pipeline(seed)
            if getattr(pipe, "uses_val", True):
                hold = (tail_holdout(data.y[idx_tr], val_frac) if val_split == "tail"
                        else stratified_holdout(data.y[idx_tr], val_frac, seed))
                fit_idx, val_idx = idx_tr[~hold], idx_tr[hold]
            else:
                fit_idx, val_idx = idx_tr, idx_tr[:0]
            pipe.fit(data.X[fit_idx], data.y[fit_idx], data.X[val_idx], data.y[val_idx])
            if history is not None:   # per-epoch curves of deep models (training diagnostics)
                collect_history(history, pipe, pipeline=name, subject=u, seed=seed)
            proba = pipe.predict_proba(data.X[m_te])
            if log:
                log(
                    f"[{name}] {u} seed {seed}: fit {len(fit_idx)}, val {len(val_idx)}, "
                    f"test {int(m_te.sum())} trials"
                )
            unit = [(name, u, 0, seed, int(yt), int(p), float(pr))
                    for yt, p, pr in zip(data.y[m_te], predicted_labels(pipe, proba), proba[:, -1])]
            rows.extend(unit)
            keys.extend(te_keys)
            if store is not None:
                store.put_model(key, pipe, proba, y=data.y[m_te], session=session[m_te],
                                trial=trial_id[m_te])
                store.put(key, unit)
    if not rows:
        raise ValueError(f"[{name}] no subject has both train and test sessions")
    per, trials = aggregate_trials(rows)
    trials["session"] = [str(k[0]) for k in keys]
    trials["trial"] = [int(k[1]) for k in keys]
    return per, trials
