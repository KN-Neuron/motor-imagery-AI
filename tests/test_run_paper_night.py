"""scripts/run_paper_night.sh in DRY_RUN mode: the paper matrix is well formed, computes nothing."""
import os
import pathlib
import shlex
import subprocess

from src.eval.pipelines import make_registry


def _dry(tmp_path, **env):
    e = {**os.environ, "DRY_RUN": "1", "ROOT": str(tmp_path / "paper"), **env}
    r = subprocess.run(["bash", "scripts/run_paper_night.sh"], capture_output=True, text=True,
                       env=e)
    assert r.returncode == 0, r.stderr
    return [shlex.split(line) for line in r.stdout.splitlines() if line.startswith("python ")]


def _opt(cmd, name):
    i = cmd.index(name)
    out = []
    for tok in cmd[i + 1:]:
        if tok.startswith("--"):
            break
        out.append(tok)
    return out


def test_matrix_is_well_formed(tmp_path):
    cmds = _dry(tmp_path)
    unified = [c for c in cmds if c[1] == "scripts/run_unified.py"]
    assert len(unified) == 17 + 21          # + normalization ablation
    cfgs = [_opt(c, "--config")[0] for c in unified if _opt(c, "--mode") == ["session"]]
    # highpass equals none at 7-30 Hz: in session mode only as the z-score baseline of the
    # normalization ablation, never in an EOG comparison
    assert cfgs.count("configs/unified/bipolar3_highpass.yaml") == 1
    hp_out = str(tmp_path / "paper" / "session_bipolar3_highpass")
    users = [c for c in cmds
             if c[1] == "scripts/compare_unified.py" and any(hp_out in x for x in c)]
    assert users and all("compare_norm_session_" in _opt(c, "--out")[0] for c in users)
    for v in ("no_eog", "highpass", "regression_eog"):
        assert f"configs/unified/bipolar3_wb_{v}.yaml" in cfgs
    reg = make_registry()
    outs = []
    for c in unified:
        assert pathlib.Path(_opt(c, "--config")[0]).exists()
        assert set(_opt(c, "--pipelines")) <= set(reg), _opt(c, "--pipelines")
        assert _opt(c, "--mode")[0] in ("within", "cross", "pooled", "session")
        assert _opt(c, "--seeds") == ["0", "1", "2", "3", "4"] and "--resume" in c
        outs.append(_opt(c, "--out")[0])
    assert len(set(outs)) == len(outs)                      # no two runs share an output directory
    assert sum("--eog-control" in c for c in unified) == 2      # binary and 4-class session runs
    assert any(c[1] == "scripts/run_eog_control.py" for c in cmds)
    typing = [c for c in cmds if c[1] == "scripts/typing_cost.py"]
    assert len(typing) == 4
    for c in typing:
        assert all(spec.split("=", 1)[1] in outs for spec in _opt(c, "--runs"))
    compare = [c for c in cmds if c[1] == "scripts/compare_unified.py"]
    # 3 per model (4 models) + within_bnci + binary vs full + 5 protocols x 3 models (normalization)
    assert len(compare) == 3 * 4 + 2 + 5 * 3
    for c in compare:                                       # compare reads only runs of the matrix
        labels = []
        for spec in _opt(c, "--runs"):
            labels.append(spec.split("=", 1)[0])
            assert spec.split("=", 1)[1] in outs + [str(tmp_path / "paper" / "eog_control")]
        if "--reference" in c:                              # reference is one of the compared runs
            ref_label, ref_pipe = _opt(c, "--reference")[0].split(":")
            assert ref_label in labels and ref_pipe in _opt(c, "--pipelines")
    assert not (tmp_path / "paper").exists()                # dry run computes nothing


def test_phase_selection_and_options(tmp_path):
    cmds = _dry(tmp_path, PHASES="session", SEEDS="0", DEVICE="mps", DATA_DIR="/data/eegmmidb")
    assert cmds and all(c[1] == "scripts/run_unified.py" for c in cmds)
    assert all(_opt(c, "--mode") == ["session"] for c in cmds)
    assert all(_opt(c, "--seeds") == ["0"] and _opt(c, "--device") == ["mps"] for c in cmds)
    assert all(_opt(c, "--data-dir") == ["/data/eegmmidb"] for c in cmds)
