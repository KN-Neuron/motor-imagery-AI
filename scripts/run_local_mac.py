"""run_benchmark.py on an Apple Silicon Mac (no CUDA).

    python scripts/run_local_mac.py --data-dir ~/documents/datasets/eegmmidb

Runs the main imagery and movement configs into results/local/. EEGNet trains on the Apple
GPU (mps) and ShallowConvNet on the CPU, because each is several times faster there.
Cheap sklearn pipelines go first. Finished pipelines are reused after an interruption.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_benchmark  # noqa: E402
from src.eval.pipelines import make_registry  # noqa: E402

RUNS = ("mi_reg_mu_beta_nocue", "mm_reg_mu_beta_nocue")
ORDER = ("csp_lda", "ts_lr", "eegnet", "shallow", "eegnet_maxnorm")


def mac_registry(epochs: int = 50) -> dict:
    reg = make_registry(epochs=epochs, device="mps")
    reg["shallow"] = make_registry(epochs=epochs, device="cpu")["shallow"]
    return reg


def ordered(grid: list) -> list:
    """sklearn first, then networks; the z-scored EEGNet before the other networks."""
    return sorted(grid, key=lambda g: (ORDER.index(g[0]), g[1] != "zscore_subject_channel"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results/local")
    a = ap.parse_args()
    run_benchmark.make_registry = mac_registry
    for name in RUNS:
        cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
        cfg["eval"]["grid"] = ordered(cfg["eval"]["grid"])
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"##### {name}", flush=True)
        sys.argv = ["run_benchmark", "--config", str(out / "config.yaml"), "--out", str(out),
                    "--data-dir", str(Path(a.data_dir).expanduser())]
        run_benchmark.main()
    print("##### ALL DONE", flush=True)


if __name__ == "__main__":
    main()
