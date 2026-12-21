"""ITR and the BrainBoard typing-cost model: exact values, limits, monotonicity, script."""

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.eval.stats import wolpaw_itr
from src.eval.typing_cost import (
    BRAINBOARD_STATIC,
    char_costs,
    char_weights,
    chars_per_minute,
    expected_actions,
    ring_moves,
)


def test_wolpaw_itr_known_values():
    assert wolpaw_itr(1.0, 2) == pytest.approx(1.0)
    assert wolpaw_itr(1.0, 4) == pytest.approx(2.0)
    assert wolpaw_itr(0.5, 2) == 0.0 and wolpaw_itr(0.3, 2) == 0.0 and wolpaw_itr(0.25, 4) == 0.0
    # binary: 1 - H(p)
    p = 0.8
    assert wolpaw_itr(p, 2) == pytest.approx(1 + p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert np.all(np.diff(wolpaw_itr(np.linspace(0.51, 1.0, 50), 2)) > 0)


def test_ring_moves_perfect_decoder_is_shortest_distance():
    for n in (5, 6):
        for t in range(n):
            assert ring_moves(n, 0, t, 1.0) == pytest.approx(min(t, n - t))


def test_ring_moves_known_chain():
    # 3-ring, target 1 step away: E = 1 + (1 - p) * E_other; the other side is also 1 step away
    p = 0.7
    assert ring_moves(3, 0, 1, p) == pytest.approx(1 / p)
    # 4-ring: E1 = 1 + (1 - p) * E2 and the antipode E2 = 1 + E1 (any move gets to distance 1)
    # -> E1 = (2 - p) / p
    e1 = (2 - p) / p
    assert ring_moves(4, 0, 1, p) == pytest.approx(e1)
    assert ring_moves(4, 0, 2, p) == pytest.approx(1 + e1)


def test_char_costs_and_monotonicity():
    costs = char_costs(BRAINBOARD_STATIC, 1.0)
    assert costs["a"] == 2 and costs["b"] == 3 and costs["d"] == 5 and costs["?"] == 1 + 1 + 1 + 1
    w = char_weights(None, BRAINBOARD_STATIC)
    assert sum(w.values()) == pytest.approx(1.0) and len(w) == 30
    a = [expected_actions(BRAINBOARD_STATIC, p, w) for p in (0.55, 0.666, 0.835, 1.0)]
    assert all(x > y for x, y in zip(a, a[1:]))
    assert expected_actions(BRAINBOARD_STATIC, 1.0, w, p_blink=0.5) == pytest.approx(a[-1] + 2)
    assert chars_per_minute(15.0, 4.0) == pytest.approx(1.0)
    wt = char_weights("aaa b!", BRAINBOARD_STATIC)
    assert wt == {"a": 0.6, " ": 0.2, "b": 0.2}
    with pytest.raises(ValueError):
        char_weights("123", BRAINBOARD_STATIC)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_typing_cost_script(tmp_path):
    for label, base in (("none", 0.8), ("reg", 0.65)):
        d = tmp_path / label
        d.mkdir()
        pd.DataFrame(
            {
                "pipeline": ["eegnet|bci_iv_2a"] * 4 + ["csp_lda|bci_iv_2a"] * 4,
                "subject_uid": [f"bci_iv_2a:0{i}" for i in range(1, 5)] * 2,
                "dataset": "bci_iv_2a",
                "acc": [base, base + 0.05, base - 0.05, base] * 2,
                "n_trials": 144,
                "n_correct": 100,
            }
        ).to_csv(d / "per_subject.csv", index=False)
    per, summ, curve = _script("typing_cost").main(
        [
            "--runs",
            f"none={tmp_path / 'none'}",
            f"reg={tmp_path / 'reg'}",
            "--pipelines",
            "eegnet",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert set(summ.condition) == {"none:eegnet", "reg:eegnet"}
    s = summ.set_index("condition")
    assert s.loc["none:eegnet", "chars_per_min"] > s.loc["reg:eegnet", "chars_per_min"]
    assert curve.chars_per_min.is_monotonic_increasing
    # F14: the ITR of the mean accuracy is reported next to the mean ITR and is not above it
    assert (s.itr_of_mean_acc <= s.itr_bits + 1e-12).all()
    assert "ITR of mean acc." in (tmp_path / "out" / "report.md").read_text()
    for f in ("per_subject.csv", "summary.csv", "curve.csv", "report.md", "typing_cost.png"):
        assert (tmp_path / "out" / f).exists()
