import numpy as np
import pandas as pd

from scripts.make_report_figures import make, value
from scripts.report_stats import compare_mi_mm, friedman_nemenyi, pairwise_wilcoxon, run


def test_value_parses_both_decimal_styles():
    assert value("**66.6 [64.2, 69.1]**") == (66.6, 64.2, 69.1)
    assert value("66,6 [64,2; 69,1]") == (66.6, 64.2, 69.1)
    assert value("68.5") == (68.5, None, None)
    assert value("n/a") is None


def test_figures_from_docs(tmp_path):
    paths = make(tmp_path)
    assert len(paths) == 7 and all(p.stat().st_size > 0 for p in paths)


def test_friedman_nemenyi_ranks_clear_winner():
    rng = np.random.RandomState(0)
    base = rng.rand(40)
    acc = pd.DataFrame({"good": base + .2, "mid": base + .1, "bad": base})
    stat, p, ranks, pairs, cd_05 = friedman_nemenyi(acc)
    assert p < 1e-6 and list(ranks.index) == ["good", "mid", "bad"] and ranks["good"] == 1
    assert cd_05 > 0 and (pairs.p < .05).all()


def test_pairwise_wilcoxon_adjusts_holm():
    rng = np.random.RandomState(1)
    base = rng.rand(30)
    acc = pd.DataFrame({"a": base + .15, "b": base + .05, "c": base})
    w = pairwise_wilcoxon(acc)
    assert len(w) == 3 and (w.p_holm >= w.p_raw).all() and (w.p_holm < 0.05).all()


def test_report_stats_end_to_end(tmp_path):
    rows = [(m, s, 0, 0, t % 2, t % 2 if t % k else 1 - t % 2, 0.8 if t % 2 else 0.2, 0)
            for k, m in ((3, "a"), (5, "b"), (7, "c")) for s in range(1, 6) for t in range(20)]
    mi_dir = tmp_path / "mi"
    mm_dir = tmp_path / "mm"
    mi_dir.mkdir()
    mm_dir.mkdir()
    df = pd.DataFrame(rows, columns=["pipeline", "subject", "fold", "seed", "y", "pred", "p_last", "correct"])
    df.to_csv(mi_dir / "per_trial.csv", index=False)
    df.to_csv(mm_dir / "per_trial.csv", index=False)
    out = run(mi_dir, compare_mm=mm_dir)
    txt = (out / "metrics.md").read_text()
    assert "Friedman" in txt and "Wilcoxon" in txt
    assert (out / "confusion.png").exists() and (out / "roc.png").exists() and (out / "subject_dist.png").exists()
    assert (out / "cd_diagram.png").exists()
    assert len(pd.read_csv(out / "nemenyi.csv")) == 3
    assert len(pd.read_csv(out / "wilcoxon.csv")) == 3
    assert (out / "mi_vs_mm.csv").exists()
    compare_mi_mm(mi_dir, mm_dir, out)
