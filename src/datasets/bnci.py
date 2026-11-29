"""BCI Competition IV 2a / 2b adapters: MOABB downloads the files, a thin .mat reader adds what MOABB drops."""

from __future__ import annotations

from src.datasets.contract import DatasetConfig, RawRecord


def bnci_paths(dataset: str, subject: int) -> list[str]:
    """[T path, E path] of one subject through MOABB (BNCI2014_001 / BNCI2014_004 ``data_path``)."""
    raise NotImplementedError


def read_bnci_mat(path: str) -> list[dict]:
    """One dict per run of a BNCI .mat file: X (n, ch) in uV, trial (1-based trial-start samples),
    y (1-based classes), artifacts (0/1 per trial), fs."""
    raise NotImplementedError


def load_bci_iv_2a(cfg: DatasetConfig) -> list[RawRecord]:
    raise NotImplementedError


def load_bci_iv_2b(cfg: DatasetConfig) -> list[RawRecord]:
    raise NotImplementedError
