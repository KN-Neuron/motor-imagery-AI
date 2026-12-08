"""The loader reports where the data comes from: real recordings or synthetic fixtures."""
import logging

import pytest

import src.datasets.bnci as bnci
from src.datasets import DatasetConfig, load_dataset, register_adapter
from tests.synthetic_datasets import adapter_for, make_record


def test_pytest_session_is_synthetic():
    import os
    assert os.environ["MI_DATA_SOURCE"] == "synthetic"


def test_info_and_log_say_synthetic(caplog):
    register_adapter("bci_iv_2b", adapter_for("bci_iv_2b"))
    with caplog.at_level(logging.INFO):
        d = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    assert d.info["data_source"] == "synthetic"
    assert "[SYNTHETIC DATA]" in caplog.text and "[REAL DATA]" not in caplog.text
    assert "synthetic generator" in caplog.text                    # origin of the records is logged


def test_declared_real_is_reported_real_when_env_is_not_set(monkeypatch, caplog):
    monkeypatch.delenv("MI_DATA_SOURCE")

    def adapter(cfg):
        recs = [make_record("bci_iv_2b", 1)]
        recs[0].source, recs[0].origin = "real", "/data/B01T.mat"
        return recs
    register_adapter("bci_iv_2b", adapter)
    with caplog.at_level(logging.INFO):
        d = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    assert d.info["data_source"] == "real" and "[REAL DATA]" in caplog.text and "/data/B01T.mat" in caplog.text


def test_unspecified_source_is_flagged_unknown(monkeypatch, caplog):
    monkeypatch.delenv("MI_DATA_SOURCE")

    def adapter(cfg):
        r = make_record("bci_iv_2b", 1)
        r.source = "UNSPECIFIED"
        return [r]
    register_adapter("bci_iv_2b", adapter)
    with caplog.at_level(logging.INFO):
        d = load_dataset("bci_iv_2b", DatasetConfig(eog="none"))
    assert d.info["data_source"] == "unknown" and "[DATA SOURCE UNKNOWN]" in caplog.text


def test_mixing_real_and_synthetic_records_is_an_error(monkeypatch):
    monkeypatch.delenv("MI_DATA_SOURCE")

    def adapter(cfg):
        a, b = make_record("bci_iv_2b", 1), make_record("bci_iv_2b", 2)
        a.source = "real"
        return [a, b]
    register_adapter("bci_iv_2b", adapter)
    with pytest.raises(ValueError, match="mix"):
        load_dataset("bci_iv_2b", DatasetConfig(eog="none"))


def test_real_adapters_declare_real_independent_of_env(tmp_path, monkeypatch):
    from tests.test_adapter_bnci import _run, _save   # tiny .mat files in the real layout
    _save(tmp_path / "B01T.mat", [_run(6, [251, 2501], [1, 2], [0, 0], 40)] * 3)
    _save(tmp_path / "B01E.mat", [_run(6, [251, 2501], [1, 2], [0, 0], 40)] * 2)
    monkeypatch.setattr(bnci, "bnci_paths", lambda ds, s: [str(tmp_path / "B01T.mat"), str(tmp_path / "B01E.mat")])
    recs = bnci.load_bci_iv_2b(DatasetConfig(subjects=(1,)))
    assert all(r.source == "real" and "B01" in r.origin for r in recs)
