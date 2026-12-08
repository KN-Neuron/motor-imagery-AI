"""scripts/run_unified.py end to end on synthetic adapters: the run log must say SYNTHETIC everywhere."""
import importlib.util
import pathlib

from src.datasets import register_adapter
from tests.synthetic_datasets import adapter_for


def _script():
    spec = importlib.util.spec_from_file_location("run_unified", pathlib.Path("scripts/run_unified.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_main_runs_and_logs_badges(tmp_path):
    for n in ("bci_iv_2a", "bci_iv_2b"):
        register_adapter(n, adapter_for(n, subjects=(1, 2, 3, 4), n_trials=12))
    out = tmp_path / "out"
    _script().main(["--config", "configs/unified/bipolar3_highpass.yaml", "--datasets", "bci_iv_2a", "bci_iv_2b",
                    "--pipelines", "csp_lda", "--n-outer", "2", "--cache-dir", str(tmp_path / "cache"),
                    "--out", str(out)])
    log = (out / "run.log").read_text()
    assert "[SYNTHETIC DATA]" in log and "[REAL DATA]" not in log and "\x1b" not in log
    for section in ("LOADING DATA", "DATA SUMMARY", "EVALUATION", "RESULT"):
        assert section in log
    assert (out / "summary.csv").exists() and "csp_lda" in (out / "summary.csv").read_text()
    import json
    assert json.loads((out / "run_meta.json").read_text())["data_source"] == "synthetic"   # saved with the results
