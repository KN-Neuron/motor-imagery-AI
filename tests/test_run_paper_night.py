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


def test_full_run_refuses_an_unfrozen_configuration(tmp_path):
    e = {k: v for k, v in os.environ.items()
         if k not in ("DRY_RUN", "SMOKE", "ALLOW_UNFROZEN", "MNE_DATA")}
    e["ROOT"] = str(tmp_path / "paper")
    r = subprocess.run(["bash", "scripts/run_paper_night.sh"], capture_output=True, text=True,
                       env=e)
    assert r.returncode == 1          # stops before any computation (no tag, or no MNE_DATA)
    tagged = subprocess.run(["git", "tag", "--points-at", "HEAD", "--list", "paper-frozen*"],
                            capture_output=True, text=True).stdout.strip()
    assert tagged or "configuration not frozen" in r.stdout
    assert not (tmp_path / "paper" / "env" / "git.txt").exists()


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
    assert len(unified) == 17 + 21 + 3 + 2 + 4  # + normalization + window + exclusion sensitivity + null
    cfgs = [_opt(c, "--config")[0] for c in unified if _opt(c, "--mode") == ["session"]]
    # highpass equals none at 7-30 Hz: in session mode only as the z-score baseline of the
    # normalization ablation, never in an EOG comparison
    assert cfgs.count("configs/unified/bipolar3_highpass.yaml") == 1
    hp_out = str(tmp_path / "paper" / "session_bipolar3_highpass")
    users = [c for c in cmds
             if c[1] == "scripts/compare_unified.py" and any(hp_out in x for x in c)]
    outs_users = [_opt(c, "--out")[0] for c in users]
    assert users and all("compare_norm_session_" in o or "compare_window_session_" in o
                         for o in outs_users)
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
    assert len(typing) == 5          # one per model in PIPES
    hf = [c for c in cmds if c[1] == "scripts/run_hands_feet_control.py"]
    conf = [c for c in cmds if c[1] == "scripts/confirmatory_tests.py"]
    assert len(conf) == 1 and cmds.index(conf[0]) == len(cmds) - 3     # after all runs
    equiv = [c for c in cmds if c[1] == "scripts/equivalence_tests.py"]   # post hoc, after compares
    assert len(equiv) == 1 and cmds.index(equiv[0]) == len(cmds) - 2
    assert cmds[-1][1] == "scripts/collect_results.py"              # then collect everything
    assert _opt(conf[0], "--root") == [str(tmp_path / "paper")]
    assert len(hf) == (1 if os.environ.get("DATA_DIR") else 0)
    for c in typing:
        assert all(spec.split("=", 1)[1] in outs for spec in _opt(c, "--runs"))
    resid = [c for c in cmds if c[1] == "scripts/eog_residual_test.py"]
    assert len(resid) == 4 and all(_opt(c, "--eeg-run")[0] in outs for c in resid)
    assert all(_opt(c, "--eog-run") == [str(tmp_path / "paper" / "eog_control")] for c in resid)
    compare = [c for c in cmds if c[1] == "scripts/compare_unified.py"]
    # 3 per model (5 models incl. fbcsp_mu_beta) + within_bnci per model (5) + binary vs full
    # + 5 protocols x 3 models (normalization) + window: 3 protocols x 5 models
    # + exclusions: 2 classical models + wide-band-only fbcsp (1)
    # + transfer and session vs LOSO: 5 models x 2 target datasets
    assert len(compare) == 3 * 5 + 5 + 1 + 5 * 3 + 3 * 5 + 2 + 1 + 5 * 2
    wb_unified = [c for c in unified if "bipolar3_wb_" in _opt(c, "--config")[0]]
    assert wb_unified and all("fbcsp" in _opt(c, "--pipelines") for c in wb_unified)
    assert all("fbcsp_mu_beta" in _opt(c, "--pipelines") for c in unified
               if _opt(c, "--mode") == ["session"] and "bipolar3_no_eog" in _opt(c, "--config")[0])
    excl = [c for c in unified if "excl_" in _opt(c, "--config")[0]]
    assert len(excl) == 2 and all(_opt(c, "--datasets") == ["physionet"] for c in excl)
    assert all(_opt(c, "--pipelines") == ["csp_lda_k2", "ts_lr"] for c in excl)
    for c in compare:                                       # compare reads only runs of the matrix
        labels = []
        for spec in _opt(c, "--runs"):
            labels.append(spec.split("=", 1)[0])
            assert spec.split("=", 1)[1] in outs + [str(tmp_path / "paper" / "eog_control")]
        if "--reference" in c:                              # reference is one of the compared runs
            ref_label, ref_pipe = _opt(c, "--reference")[0].split(":")
            assert ref_label in labels and ref_pipe in _opt(c, "--pipelines")
    assert not (tmp_path / "paper").exists()                # dry run computes nothing


def test_hands_feet_phase_needs_physionet_data(tmp_path):
    cmds = _dry(tmp_path, PHASES="handsfeet", DATA_DIR="/data/eegmmidb")
    assert len(cmds) == 1 and cmds[0][1] == "scripts/run_hands_feet_control.py"
    assert _opt(cmds[0], "--data-dir") == ["/data/eegmmidb"]
    assert _opt(cmds[0], "--out") == [str(tmp_path / "paper" / "hands_feet_control")]


def test_phase_selection_and_options(tmp_path):
    cmds = _dry(tmp_path, PHASES="session", SEEDS="0", DEVICE="mps", DATA_DIR="/data/eegmmidb")
    assert cmds and all(c[1] == "scripts/run_unified.py" for c in cmds)
    assert all(_opt(c, "--mode") == ["session"] for c in cmds)
    assert all(_opt(c, "--seeds") == ["0"] and _opt(c, "--device") == ["mps"] for c in cmds)
    assert all(_opt(c, "--data-dir") == ["/data/eegmmidb"] for c in cmds)


def test_lean_profile_and_regularization(tmp_path):
    cmds = _dry(tmp_path, PROFILE="lean")
    unified = [c for c in cmds if c[1] == "scripts/run_unified.py"]
    assert all(_opt(c, "--seeds") == ["0", "1", "2"] for c in unified)
    assert not any("shallow" in _opt(c, "--pipelines") for c in unified)
    assert all(_opt(c, "--patience") == ["10"] and _opt(c, "--weight-decay") == ["0.0001"]
               for c in unified)
    norm = {_opt(c, "--out")[0].split("/")[-1]: _opt(c, "--pipelines") for c in unified
            if "/norm_" in _opt(c, "--out")[0]}
    assert all(("eegnet" in p) == name.endswith("_within_bnci") for name, p in norm.items())
    full = _dry(tmp_path, PATIENCE="", WEIGHT_DECAY="")
    assert not any("--patience" in c or "--weight-decay" in c for c in full)


def test_window_ablation_pairs_runs_with_their_baselines(tmp_path):
    cmds = _dry(tmp_path)
    unified = {_opt(c, "--out")[0]: c for c in cmds if c[1] == "scripts/run_unified.py"}
    win = [c for o, c in unified.items() if "/window0_" in o]
    assert len(win) == 3
    assert all(_opt(c, "--config") == ["configs/unified/bipolar3_window0.yaml"] for c in win)
    for c in cmds:
        if c[1] == "scripts/compare_unified.py" and "compare_window_" in _opt(c, "--out")[0]:
            base, w0 = (spec.split("=", 1)[1] for spec in _opt(c, "--runs"))
            b, w = unified[base], unified[w0]
            for opt in ("--mode", "--datasets", "--n-outer", "--min-val-subjects", "--seeds"):
                assert (opt in b) == (opt in w), opt
                assert opt not in b or _opt(b, opt) == _opt(w, opt), opt
            assert _opt(c, "--pipelines")[0] in _opt(b, "--pipelines")
