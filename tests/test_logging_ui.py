import logging

import pandas as pd
import pytest

from src import logging_ui as ui


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("MI_DATA_SOURCE", raising=False)
    yield
    logging.getLogger().handlers.clear()


def test_badges_and_validation():
    assert ui.data_badge("real") == "[REAL DATA]"
    assert ui.data_badge("synthetic") == "[SYNTHETIC DATA]"
    assert ui.data_badge("unknown") == "[DATA SOURCE UNKNOWN]"
    with pytest.raises(ValueError):
        ui.data_badge("fake")
    with pytest.raises(ValueError):
        ui.set_data_source("fake")


def test_effective_source_env_overrides_declared(monkeypatch):
    assert ui.effective_source("real") == "real" and ui.effective_source("UNSPECIFIED") == "unknown"
    assert ui.effective_source(None) == "unknown"
    monkeypatch.setenv("MI_DATA_SOURCE", "synthetic")
    assert ui.effective_source("real") == "synthetic"


def test_every_log_line_carries_the_badge_and_file_is_plain_text(tmp_path):
    ui.setup_logging(tmp_path)
    log = logging.getLogger("x")
    ui.set_data_source("synthetic")
    log.info("hello")
    ui.set_data_source("real")
    log.info("world")
    text = (tmp_path / "run.log").read_text()
    lines = [ln for ln in text.splitlines() if "hello" in ln or "world" in ln]
    assert "[SYNTHETIC DATA]" in lines[0] and "[REAL DATA]" in lines[1]
    assert "\x1b" not in text


def test_default_badge_is_unknown(tmp_path):
    ui.setup_logging(tmp_path)
    logging.getLogger("x").info("before any source is set")
    assert "[DATA SOURCE UNKNOWN]" in (tmp_path / "run.log").read_text()


def test_setup_twice_does_not_duplicate_lines(tmp_path):
    ui.setup_logging(tmp_path)
    ui.setup_logging(tmp_path)
    logging.getLogger("x").info("once")
    assert (tmp_path / "run.log").read_text().count("once") == 1


def test_banner_and_table_are_in_the_log(tmp_path):
    ui.setup_logging(tmp_path)
    ui.set_data_source("real")
    ui.banner("LOADING DATA", subtitle="3 datasets")
    ui.table(pd.DataFrame({"dataset": ["physionet", "bci_iv_2a"], "trials": [4723, 2592]}), "Data summary")
    text = (tmp_path / "run.log").read_text()
    assert "LOADING DATA" in text and "3 datasets" in text and "[REAL DATA]" in text
    for token in ("dataset", "trials", "physionet", "bci_iv_2a", "4723", "2592", "Data summary"):
        assert token in text


def test_progress_yields_everything_and_logs_start_end_eta(tmp_path):
    ui.setup_logging(tmp_path)
    ui.set_data_source("synthetic")
    assert list(ui.progress(range(20), desc="fold")) == list(range(20))
    text = (tmp_path / "run.log").read_text()
    assert "fold" in text and "100%" in text and "ETA" in text and "[SYNTHETIC DATA]" in text
