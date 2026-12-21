"""Hands/feet control, synthetic: a planted F7 - F8 offset in ONE task shows only there."""
import numpy as np
import pandas as pd

from scripts.run_hands_feet_control import evaluate, paired, summarize
from src.datasets.contract import UnifiedData
from src.datasets.montage import COMMON22

CH = list(dict.fromkeys(COMMON22 + ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8"]))


def _data(plant: bool, n_sub=12, n_tr=40, seed=0) -> UnifiedData:
    rng = np.random.RandomState(seed)
    X = rng.randn(n_sub * n_tr, len(CH), 560).astype(np.float32)
    y = np.tile([0, 1], n_sub * n_tr // 2)
    if plant:   # opposite slow offsets on F7 and F8, sign = class (horizontal gaze)
        sign = np.where(y == 1, 1.0, -1.0)[:, None]
        X[:, CH.index("F7")] += 1.5 * sign
        X[:, CH.index("F8")] -= 1.5 * sign
    uid = np.repeat([f"physionet:{i:02d}" for i in range(n_sub)], n_tr)
    meta = pd.DataFrame({"subject_uid": uid})
    return UnifiedData(X, y, meta, {"channels": CH})


def test_planted_eye_signal_shows_only_in_its_task():
    per = pd.concat([evaluate(_data(True), "left_right", "0.5-4", 0.0),
                     evaluate(_data(False, seed=1), "hands_feet", "0.5-4", 0.0)])
    s = summarize(per).set_index(["task", "pipeline"])
    assert s.loc[("left_right", "heog_lda"), "acc"] > 0.9
    assert s.loc[("hands_feet", "heog_lda"), "acc"] < 0.6
    p = paired(per).set_index("pipeline")
    assert p.loc["heog_lda", "mean_diff"] > 0.3 and p.loc["heog_lda", "n_pairs"] == 12
