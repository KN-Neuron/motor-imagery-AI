"""Get the paper data onto a machine and check it, plus the package versions, before a long run.

    # download (BNCI 2a / 2b through MOABB into MNE_DATA, PhysioNet imagery runs through MNE)
    MNE_DATA=/data/mne python scripts/fetch_data.py --physionet-dir /data/eegmmidb
    # check only (no network): versions, private MNE API, files present
    MNE_DATA=/data/mne python scripts/fetch_data.py --check --data-dir /data/eegmmidb

Sizes: BNCI 2a + 2b about 1 GB; PhysioNet runs 4, 6, 8, 10, 12, 14 of 109 subjects about 1.5 GB.
BNCI files are CC BY-ND 4.0 and PhysioNet EEGMMIDB is ODC-By 1.0: keep both outside the repository.
Exit code 0 only if everything needed by scripts/run_paper_night.sh is in place.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# versions the paper results were produced with (requirements-paper.txt); others are warned about
PINNED_FILE = Path(__file__).resolve().parents[1] / "requirements-paper.txt"
# packages whose version changes numbers or breaks private API use: mismatch is an error
STRICT = ("mne",)
PHYSIONET_RUNS = ("R04", "R06", "R08", "R10", "R12", "R14")
# downloaded too, not required by the preflight: R01 (rest, eyes open) for scripts/smr_analysis.py
OPTIONAL_RUNS = ("R01",)
BNCI_FILES = {
    "bci_iv_2a": ("A{:02d}T.mat", "A{:02d}E.mat"),
    "bci_iv_2b": ("B{:02d}T.mat", "B{:02d}E.mat"),
}
N_PHYSIONET = 109


def pinned_versions(path: Path = PINNED_FILE) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            out[name.strip().lower()] = ver.strip()
    return out


def check_versions(pinned: dict[str, str]) -> list[str]:
    """Error messages (strict packages) and printed warnings for the rest."""
    errors = []
    for name, want in sorted(pinned.items()):
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"{name} not installed (want {want})")
            continue
        if have != want:
            msg = f"{name} {have} installed, results were produced with {want}"
            if name in STRICT:
                errors.append(msg)
            else:
                print(f"WARNING: {msg}")
    try:  # src/datasets/eog.py relies on this private helper
        from mne.preprocessing._regress import _needs_eeg_average_ref_proj  # noqa: F401
    except ImportError as e:
        errors.append(f"private MNE API used by src/datasets/eog.py is gone: {e}")
    return errors


def physionet_status(data_dir: str | None, runs=PHYSIONET_RUNS) -> tuple[int, list[str]]:
    """(number of subjects with every run, problems)."""
    from src.data.loader import find_edf_files

    if not data_dir:
        return 0, ["PhysioNet: no --data-dir (DATA_DIR); run_unified would download via kagglehub"]
    if not Path(data_dir).is_dir():
        return 0, [f"PhysioNet: {data_dir} is not a directory"]
    files = find_edf_files(data_dir, list(runs))
    complete = [s for s, f in files.items() if len(f) == len(runs)]
    problems = []
    if (
        len(complete) < N_PHYSIONET - 5
    ):  # a few subjects may be absent from mirrors; most must be there
        problems.append(
            f"PhysioNet: only {len(complete)} subjects with all runs {list(runs)} in {data_dir}"
        )
    return len(complete), problems


def bnci_status(root: str | None) -> tuple[dict[str, int], list[str]]:
    """Subjects with both .mat files per BNCI dataset under ``root`` (MNE_DATA), problems."""
    if not root or not Path(root).is_dir():
        return {}, [f"BNCI: MNE_DATA={root!r} is not a directory"]
    found = {p.name for p in Path(root).rglob("*.mat")}
    counts, problems = {}, []
    for ds, patterns in BNCI_FILES.items():
        ok = [s for s in range(1, 10) if all(p.format(s) in found for p in patterns)]
        counts[ds] = len(ok)
        if len(ok) < 9:
            problems.append(
                f"BNCI {ds}: {len(ok)}/9 subjects with files like {[p.format(1) for p in patterns]}"
            )
    return counts, problems


def download_bnci() -> None:
    from moabb.datasets import BNCI2014_001, BNCI2014_004

    for ds in (BNCI2014_001(), BNCI2014_004()):
        for s in range(1, 10):
            ds.data_path(s, update_path=False)


def download_physionet(path: str) -> None:
    import mne

    runs = [int(r[1:]) for r in (*OPTIONAL_RUNS, *PHYSIONET_RUNS)]
    Path(path).mkdir(parents=True, exist_ok=True)
    for s in range(1, N_PHYSIONET + 1):
        mne.datasets.eegbci.load_data(s, runs, path=path, update_path=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--check", action="store_true", help="no download, only check")
    ap.add_argument("--data-dir", help="PhysioNet EDF directory to check (as DATA_DIR)")
    ap.add_argument(
        "--physionet-dir", help="download PhysioNet imagery runs here (then use it as DATA_DIR)"
    )
    ap.add_argument("--skip-physionet", action="store_true")
    ap.add_argument("--skip-bnci", action="store_true")
    a = ap.parse_args(argv)
    mne_data = os.environ.get("MNE_DATA")

    if not a.check:
        if not a.skip_bnci:
            if not mne_data:
                print("set MNE_DATA to a directory outside the repository first")
                return 2
            download_bnci()
        if not a.skip_physionet and a.physionet_dir:
            download_physionet(a.physionet_dir)
    errors = check_versions(pinned_versions())
    if not a.skip_bnci:
        counts, problems = bnci_status(mne_data)
        print(f"BNCI under {mne_data}: {counts}")
        errors += problems
    if not a.skip_physionet:
        n, problems = physionet_status(a.data_dir or a.physionet_dir)
        print(f"PhysioNet: {n} subjects with runs {list(PHYSIONET_RUNS)}")
        errors += problems
        n_opt, _ = physionet_status(a.data_dir or a.physionet_dir, runs=OPTIONAL_RUNS)
        if n_opt < n:
            print(f"WARNING: only {n_opt} subjects have {list(OPTIONAL_RUNS)} (rest run, needed only "
                  "by "
                  "scripts/smr_analysis.py; make paper-fetch downloads it)")
    for e in errors:
        print(f"ERROR: {e}")
    print("preflight OK" if not errors else f"preflight: {len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
