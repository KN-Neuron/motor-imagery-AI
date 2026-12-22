"""Adapter registry. Adapters return ``list[RawRecord]`` (see contract.py); built-ins load lazily."""

from __future__ import annotations

from src.datasets.contract import DATASETS, Adapter

_CUSTOM: dict[str, Adapter] = {}


def register_adapter(name: str, adapter: Adapter) -> None:
    _CUSTOM[name] = adapter


def get_adapter(name: str) -> Adapter:
    if name in _CUSTOM:
        return _CUSTOM[name]
    if name == "physionet":
        from src.datasets.physionet import load_physionet
        return load_physionet
    if name == "bci_iv_2a":
        from src.datasets.bnci import load_bci_iv_2a
        return load_bci_iv_2a
    if name == "bci_iv_2b":
        from src.datasets.bnci import load_bci_iv_2b
        return load_bci_iv_2b
    if name == "dreyer2023":
        from src.datasets.dreyer import load_dreyer2023
        return load_dreyer2023
    raise ValueError(f"unknown dataset '{name}', choose from {DATASETS}")
