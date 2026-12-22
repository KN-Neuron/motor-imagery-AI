"""
Nested Leave-N-Subjects-Out (N-LNSO), Del Pup et al. 2025 (arXiv:2505.13021).

Outer loop: disjoint groups of subjects, each subject is TEST exactly once.
Inner loop: validation subjects drawn from the remaining (training) subjects;
used only for checkpoint / hyperparameter selection. The test fold is touched
once per (pipeline, fold, seed), for the final prediction.
"""

from __future__ import annotations

from typing import Callable, Iterator

import time

import numpy as np
import pandas as pd


def nlnso_splits(
    subjects, n_outer: int = 5, val_frac: float = 0.15, seed: int = 0, min_val: int = 1,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (fold, train_subjects, val_subjects, test_subjects), all disjoint.
    ``n_outer=0`` (or >= number of subjects) is leave-one-subject-out. ``min_val``: lower bound on
    the number of validation subjects (default 1 keeps the historical splits)."""
    uniq = np.array(sorted(set(subjects)))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(uniq)
    folds = np.array_split(perm, n_outer if 0 < n_outer < len(uniq) else len(uniq))
    for k, test in enumerate(folds):
        rest = np.array([s for s in perm if s not in set(test)])
        n_val = max(min_val, int(round(len(rest) * val_frac)))
        if n_val >= len(rest):
            raise ValueError(f"{n_val} validation subjects leave no training subject "
                             f"({len(rest)} left)")
        # inner split is deterministic per outer fold
        inner = np.random.RandomState(seed + 1000 + k).permutation(rest)
        yield k, np.sort(inner[n_val:]), np.sort(inner[:n_val]), np.sort(test)


def predicted_labels(pipe, proba: np.ndarray) -> np.ndarray:
    """Class labels from ``predict_proba`` columns. Columns follow ``pipe.classes_`` when the
    pipeline has it (sklearn: only the classes seen in training), so a missing training class cannot
    shift every label; otherwise column index = label (all classes present)."""
    classes = getattr(pipe, "classes_", None)
    idx = proba.argmax(1)
    return np.asarray(classes)[idx] if classes is not None else idx


def run_nlnso(
    X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
    make_pipeline: Callable[[int], object], name: str,
    n_outer: int = 5, seeds=(0,), val_frac: float = 0.15, split_seed: int = 0,
    balance_eval: bool = False, log: Callable[[str], None] | None = None, history: list | None = None,
    min_val: int = 1, store=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    ``store``: optional ``src.eval.resume.FoldStore``; finished (fold, seed) units are saved there
    and reused instead of retrained (their training history is then not collected again).
    ``make_pipeline(seed)`` returns an object with
    ``fit(X_tr, y_tr, X_val, y_val)`` and ``predict_proba(X) -> (n, n_classes)``.
    Returns (per_subject_df, per_trial_df). Per-subject accuracy is averaged
    over seeds; seeds are NOT independent samples. ``history``: list that receives one
    DataFrame of per-epoch curves per (fold, seed) for pipelines that record ``history_``.
    """
    trial_rows = []
    t0, n_runs = time.time(), 0
    for fold, tr, va, te in nlnso_splits(subjects, n_outer, val_frac, split_seed, min_val):
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        m_tr, m_va, m_te = (np.isin(subjects, g) for g in (tr, va, te))
        for seed in seeds:
            key = f"fold{fold}_seed{seed}"
            cached = store.get(key) if store is not None else None
            if cached is not None:
                trial_rows.extend(cached)
                if log:
                    log(f"[{name}] fold {fold + 1}/{n_outer} seed {seed} loaded from checkpoint")
                continue
            pipe = make_pipeline(seed)
            pipe.fit(X[m_tr], y[m_tr], X[m_va], y[m_va])
            proba = pipe.predict_proba(X[m_te])  # test used once, after selection
            pred = predicted_labels(pipe, proba)
            if history is not None:
                collect_history(history, pipe, pipeline=name, fold=fold, seed=seed)
            n_runs += 1
            if log:
                log(f"[{name}] fold {fold + 1}/{n_outer} seed {seed} done, {time.time() - t0:.0f}s elapsed")
            rows = [(name, int(s), fold, seed, int(yt), int(p), float(pr))
                    for s, yt, p, pr in zip(subjects[m_te], y[m_te], pred, proba[:, -1])]
            trial_rows.extend(rows)
            if store is not None:
                store.put_model(key, pipe, proba, y=y[m_te], subject=subjects[m_te])
                store.put(key, rows)
    return aggregate_trials(trial_rows)


def collect_history(history: list, pipe, **tags) -> None:
    h = getattr(pipe, "history_", None)
    if h is not None:
        history.append(h.assign(best_epoch=pipe.best_epoch_,
                                stopped_epoch=getattr(pipe, "stopped_epoch_", None), **tags))


def aggregate_trials(trial_rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(name, subject, fold, seed, y, pred, p_last) rows -> (per_subject_df, per_trial_df)."""
    trials = pd.DataFrame(trial_rows, columns=["pipeline", "subject", "fold", "seed", "y", "pred", "p_last"])
    trials["correct"] = (trials.y == trials.pred).astype(int)
    keys = ["pipeline", "subject", "seed"]
    per = trials.groupby(keys).agg(n_trials=("correct", "size"),
                                   n_correct=("correct", "sum")).reset_index()
    per["acc"] = per.n_correct / per.n_trials
    # balanced accuracy and Cohen's kappa (the BCI Competition IV 2a metric) per (subject, seed)
    extra = trials.groupby(keys).apply(_agreement, include_groups=False).reset_index()
    per = per.merge(extra, on=keys)
    per = per.groupby(["pipeline", "subject"]).agg(
        n_trials=("n_trials", "first"), n_correct=("n_correct", "mean"), acc=("acc", "mean"),
        bal_acc=("bal_acc", "mean"), kappa=("kappa", "mean")).reset_index()
    return per, trials


def _agreement(g: pd.DataFrame) -> pd.Series:
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

    labels = np.union1d(g.y.unique(), g.pred.unique())
    if len(labels) < 2:   # a single class in y and pred: kappa undefined, agreement is perfect
        return pd.Series({"bal_acc": float((g.y == g.pred).mean()), "kappa": np.nan})
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # one class in y: sklearn warns, value still defined
        return pd.Series({"bal_acc": balanced_accuracy_score(g.y, g.pred),
                          "kappa": cohen_kappa_score(g.y, g.pred)})
