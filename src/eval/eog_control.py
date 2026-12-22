"""
Ocular-leakage control: how well do the EOG channels ALONE predict the class?

If EOG alone is above chance, eye movements correlate with the cue and an EEG classifier could
exploit them through residual ocular activity. The EEG pipeline (``load_dataset``) always drops the
EOG channels, so this control reads the adapters' raw records directly. Features per trial: log
variance and mean of every EOG channel in the epoch window after band-pass; classifier: standardized
logistic regression. Evaluation: within subject, train sessions -> test sessions (``sessions.py``).
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd

from src.datasets.contract import CLASS_NAMES, RawRecord
from src.eval.nlnso import aggregate_trials


def eog_features(
    rec: RawRecord,
    tmin: float = 0.5,
    tmax: float = 4.0,
    band: tuple[float, float] = (0.5, 30.0),
    classes=CLASS_NAMES,
    return_trials: bool = False,
    phase: str = "zero",
):
    """(features (n_trials, 2 * n_eog), y) for the cues of ``classes`` in one record; y = index in
    ``classes`` (default 0 left, 1 right). ``return_trials=True`` adds a third element, the
    ``trial`` ids of the kept epochs (column ``trial`` of ``rec.trials``, the same ids the EEG
    pipeline writes to ``meta``), so EOG and EEG predictions can be paired trial by trial."""
    if "eog" not in rec.raw.get_channel_types():
        raise ValueError(f"{rec.dataset} S{rec.subject:02d}: record has no EOG channels")
    raw = rec.raw.copy().pick("eog")
    # phase="minimum": causal filter, nothing after a sample leaks into it (zero-phase smears a
    # step, e.g. a saccade, backwards in time by up to the filter length)
    raw.filter(band[0], band[1], picks="eog", phase=phase, verbose=False)
    event_id = {c: i + 1 for i, c in enumerate(classes)}
    present = set(raw.annotations.description)
    events, _ = mne.events_from_annotations(
        raw, event_id={c: k for c, k in event_id.items() if c in present}, verbose=False
    )
    sfreq = raw.info["sfreq"]
    ep = mne.Epochs(
        raw,
        events,
        {c: k for c, k in event_id.items() if k in set(events[:, 2])},
        tmin=tmin,
        tmax=tmax - 1.0 / sfreq,
        baseline=None,
        preload=True,
        verbose=False,
    )
    x = ep.get_data()
    # log variance and mean (in 10 uV units, keeps LR well scaled) per EOG channel
    feats = np.hstack([np.log(x.var(2)), x.mean(2) * 1e5])
    y = (events[ep.selection, 2] - 1).astype(np.int64)
    if not return_trials:
        return feats, y
    # rec.trials has one row per cue annotation of ANY class, in time order (as in the EEG
    # pipeline); the class events above are the rows whose description is in ``classes``
    from src.datasets.pipeline import _EVENT_ID
    all_ev, _ = mne.events_from_annotations(
        raw, event_id={c: k for c, k in _EVENT_ID.items() if c in present}, verbose=False
    )
    if len(all_ev) != len(rec.trials):
        raise ValueError(f"{rec.dataset} S{rec.subject:02d}: {len(all_ev)} cue annotations but "
                         f"{len(rec.trials)} rows in trials")
    idx = np.flatnonzero(np.isin(all_ev[:, 2], [_EVENT_ID[c] for c in classes]))
    trial = rec.trials["trial"].to_numpy(dtype=int)[idx[ep.selection]]
    return feats, y, trial


def run_eog_control(
    records: list[RawRecord],
    train_sessions,
    test_sessions,
    *,
    tmin: float = 0.5,
    tmax: float = 4.0,
    band: tuple[float, float] = (0.5, 30.0),
    phase: str = "zero",
    name: str = "eog_only_lr",
    classes=CLASS_NAMES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per subject: fit on ``train_sessions``, test on ``test_sessions``.
    Same outputs as ``run_nlnso``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train_sessions, test_sessions = set(map(str, train_sessions)), set(map(str, test_sessions))
    by_subject: dict[str, list[RawRecord]] = {}
    for r in records:
        by_subject.setdefault(f"{r.dataset}:{r.subject:02d}", []).append(r)
    rows, keys = [], []
    for uid, recs in by_subject.items():
        parts = {"train": [], "test": []}
        for r in recs:
            s = str(r.session)
            role = "train" if s in train_sessions else "test" if s in test_sessions else None
            if role:
                f, y, t = eog_features(r, tmin, tmax, band, classes, return_trials=True,
                                       phase=phase)
                parts[role].append((f, y, np.full(len(y), s, dtype=object), t))
        if not parts["train"] or not parts["test"]:
            continue
        Xtr, ytr, _, _ = (np.concatenate(v) for v in zip(*parts["train"]))
        Xte, yte, ses_te, tri_te = (np.concatenate(v) for v in zip(*parts["test"]))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)
        pred = clf.classes_[proba.argmax(1)]   # labels, also if a class is missing in training
        for yt, p, pr in zip(yte, pred, proba[:, -1]):
            rows.append((name, uid, 0, 0, int(yt), int(p), float(pr)))
        keys += list(zip(ses_te, tri_te.astype(int)))
    if not rows:
        raise ValueError("no subject has both train and test sessions with EOG")
    per, trials = aggregate_trials(rows)
    # trial ids (session, trial) for pairing with EEG predictions (scripts/eog_residual_test.py)
    trials["session"] = [str(k[0]) for k in keys]
    trials["trial"] = [int(k[1]) for k in keys]
    return per, trials


class _EogLR:
    """Standardized logistic regression on EOG features (``run_nlnso`` pipeline interface)."""

    uses_val = False

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        lr = LogisticRegression(max_iter=1000)
        self.clf = make_pipeline(StandardScaler(), lr).fit(X_tr, y_tr)
        return self

    @property
    def classes_(self):
        return self.clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba(X)


def run_eog_control_cross_subject(
    records: list[RawRecord],
    *,
    tmin: float = 0.5,
    tmax: float = 4.0,
    band: tuple[float, float] = (0.5, 30.0),
    phase: str = "zero",
    name: str = "eog_only_lr_loso",
    classes=CLASS_NAMES,
    n_outer: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EOG-only classifier, cross-subject (leave-one-subject-out by default; every session of the
    test subject is test data). Asks whether the gaze-to-class mapping GENERALIZES across people,
    which is what a cross-subject EEG model could exploit. Features are standardized per subject
    (label-free), like the EEG normalization. Same outputs as ``run_nlnso``."""
    from src.eval.nlnso import run_nlnso

    feats, ys, uids = [], [], []
    for r in records:
        f, y = eog_features(r, tmin, tmax, band, classes, phase=phase)
        feats.append(f)
        ys.append(y)
        uids += [f"{r.dataset}:{r.subject:02d}"] * len(y)
    X, y, uid = np.concatenate(feats), np.concatenate(ys), np.array(uids)
    for u in np.unique(uid):   # per-subject standardization of the features
        m = uid == u
        sd = X[m].std(0)
        X[m] = (X[m] - X[m].mean(0)) / np.where(sd > 0, sd, 1.0)
    codes, uniq = pd.factorize(uid)
    per, tr = run_nlnso(X, y, codes, lambda seed: _EogLR(), name, n_outer=n_outer)
    return per.assign(subject=uniq[per.subject]), tr.assign(subject=uniq[tr.subject])


def has_eog(records: list[RawRecord]) -> bool:
    return bool(records) and all("eog" in r.raw.get_channel_types() for r in records)


def eog_control_verdict(per: pd.DataFrame, alpha: float = 0.05, chance: float = 0.5) -> dict:
    """Group test (one-sided Wilcoxon vs chance) and the share of subjects significant on their own
    (exact binomial). ``leak`` is True when the group is above chance at ``alpha``."""
    from src.eval.stats import above_chance, n_correct_for_test, significant

    grp = above_chance(per.acc.values, chance)
    sig = significant(n_correct_for_test(per.n_correct), per.n_trials.astype(int), alpha, chance)
    return {"mean_acc": float(per.acc.mean()), "min_acc": float(per.acc.min()),
            "max_acc": float(per.acc.max()), "p_group": grp["p"],
            "n_subjects_significant": int(sig.sum()), "n_subjects": len(per),
            "leak": bool(grp["p"] < alpha)}
