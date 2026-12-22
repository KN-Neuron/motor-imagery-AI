"""Per-pipeline checkpointing so a long benchmark can be resumed after a crash."""
import hashlib
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def cfg_hash(cfg: dict) -> str:
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def part_path(out_dir, label: str, h: str, suffix: str) -> Path:
    """Path of an extra per-label file (e.g. training history) next to the resumable parts."""
    d = Path(out_dir) / "parts" / h
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}_{suffix}.csv"


TRIAL_COLUMNS = ["pipeline", "subject", "fold", "seed", "y", "pred", "p_last"]


class FoldStore:
    """Trial rows of every finished (fold, seed) or (subject, seed) unit on disk, so a run
    interrupted in the middle of a (pipeline, dataset) part loses at most the unit that was
    training. Files are written atomically (temporary file, then rename)."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.csv"

    def get(self, key: str) -> list[tuple] | None:
        p = self._path(key)
        if not p.exists():
            return None
        df = pd.read_csv(p, dtype={"subject": str})
        subj = df["subject"].map(lambda s: int(s) if s.lstrip("-").isdigit() else s)
        return [(r.pipeline, s, int(r.fold), int(r.seed), int(r.y), int(r.pred), float(r.p_last))
                for r, s in zip(df.itertuples(), subj)]

    def put(self, key: str, rows: list[tuple]) -> None:
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        pd.DataFrame(rows, columns=TRIAL_COLUMNS).to_csv(tmp, index=False)
        os.replace(tmp, p)

    def put_model(self, key: str, pipe, proba, **arrays) -> None:
        """Keep the fitted model of a (fold, seed) unit and its full test probabilities next to the
        trial rows (``models/<key>.pt`` for torch models, ``.joblib`` otherwise). ``arrays``: e.g.
        y and subject of the test trials, so the file is self-describing. Never fails the run;
        MI_SAVE_MODELS=0 turns it off."""
        if os.environ.get("MI_SAVE_MODELS", "1") == "0":
            return
        try:
            save_model(self.dir / "models" / re.sub(r"[^A-Za-z0-9_.-]", "_", key), pipe, proba, **arrays)
        except Exception as e:  # noqa: BLE001 - a model that cannot be saved must not cost the result
            warnings.warn(f"model of {key} not saved: {e!r}", stacklevel=2)

    def __len__(self) -> int:
        return len(list(self.dir.glob("*.csv")))


def save_model(stem: Path, pipe, proba, **arrays) -> Path:
    """Torch pipelines: state_dict (on CPU), hyperparameters, training history; any other pipeline:
    the whole fitted object through joblib. Both with ``proba`` (test trials x classes) and
    ``arrays``. Written atomically (temporary file, then rename)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    data = {"proba": np.asarray(proba), **{k: np.asarray(v) for k, v in arrays.items()},
            "pipeline_class": type(pipe).__name__}
    model = getattr(pipe, "model", None)
    try:
        import torch
        is_torch = isinstance(model, torch.nn.Module)
    except ImportError:  # pragma: no cover
        is_torch = False
    if is_torch:
        hp = {k: v for k, v in vars(pipe).items()
              if isinstance(v, (int, float, str, bool, type(None))) and not k.startswith("_")}
        hist = getattr(pipe, "history_", None)
        data.update(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    module_class=type(model).__name__, hparams=hp,
                    history=hist.to_dict("list") if hist is not None else None)
        path, tmp = stem.with_suffix(".pt"), stem.with_suffix(".pt.tmp")
        torch.save(data, tmp)
    else:
        import joblib
        data["model"] = pipe
        path, tmp = stem.with_suffix(".joblib"), stem.with_suffix(".joblib.tmp")
        joblib.dump(data, tmp, compress=3)
    os.replace(tmp, path)
    return path


def fold_store(out_dir, label: str, h: str) -> FoldStore:
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
    return FoldStore(Path(out_dir) / "parts" / h / f"{stem}_folds")


def run_or_load(out_dir, label: str, h: str, fn, log=print):
    """Return fn()'s (per_subject, per_trial); reuse the saved result if this
    label already finished under the same config hash."""
    d = Path(out_dir) / "parts" / h
    d.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
    p_per, p_tr = d / f"{stem}_per.csv", d / f"{stem}_trials.csv"
    if p_per.exists() and p_tr.exists():
        log(f"[{label}] done earlier, loading {p_per}")
        return pd.read_csv(p_per), pd.read_csv(p_tr)
    per, tr = fn()
    tr.to_csv(p_tr, index=False)
    per.to_csv(p_per, index=False)  # written last: marks the label as complete
    return per, tr
