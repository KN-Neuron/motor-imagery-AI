"""What produced a result: git state, package versions, platform, preprocessing code hash.

Saved next to every unified run (``run_meta.json``) so a table in the paper can be traced to a
commit.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "mne",
    "torch",
    "braindecode",
    "pyriemann",
    "moabb",
)
# modules whose code changes what ``load_dataset`` returns
PREPROC_MODULES = (
    "src/datasets",
    "src/data/normalization.py",
    # the PhysioNet adapter reads EDF files and applies subject exclusions through these
    "src/data/loader.py",
    "src/data/loading.py",
    "src/data/subjects.py",
)
# libraries whose version can change the epochs (reading, filtering, resampling, regression)
PREPROC_PACKAGES = ("mne", "moabb", "numpy", "scipy")


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def git_state() -> dict:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def package_versions(names=PACKAGES) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def code_hash(paths=PREPROC_MODULES, root: Path = ROOT) -> str:
    """md5 over the sorted ``*.py`` sources under ``paths``; changes with the preprocessing code."""
    files = []
    for p in paths:
        p = root / p
        files += sorted(p.rglob("*.py")) if p.is_dir() else [p] if p.exists() else []
    h = hashlib.md5()
    for f in files:
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def provenance() -> dict:
    return {
        "git": git_state(),
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "preproc_code_hash": code_hash(),
    }
