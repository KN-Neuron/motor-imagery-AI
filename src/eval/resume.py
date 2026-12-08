"""Per-pipeline checkpointing so a long benchmark can be resumed after a crash."""
import hashlib
import json
import os
import re
from pathlib import Path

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

    def __len__(self) -> int:
        return len(list(self.dir.glob("*.csv")))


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
