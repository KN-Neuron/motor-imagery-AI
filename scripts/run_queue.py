"""Run the queued steps of scripts/run_paper_night.sh in parallel (JOBS > 1).

    python scripts/run_queue.py --jobs 6 --root results/paper --main main.tsv --post post.tsv

Queue files: one step per line, ``name<TAB>shell command``. Order of work:
1. prepare: every distinct data setting of the queued run_unified.py commands is loaded once into
   the epoch cache (``--prepare-only``), one after another, so parallel runs never build the same
   cache;
2. main: training runs (run_unified.py, run_eog_control.py), ``--jobs`` at a time; tiny models leave
   a GPU mostly idle, so several processes share one card;
3. post: comparisons and reports, one after another (they read the finished runs).
Every step logs to ROOT/logs/<name>.log and appends (step, start, end, exit code) to
ROOT/status.tsv, like the serial night script. A failed step never stops the others; training steps
whose data preparation failed are skipped (exit code 125 in status.tsv).
"""

from __future__ import annotations

import argparse
import hashlib
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# options that change which data are loaded (everything else only changes training / output)
DATA_OPTS = (
    "--config",
    "--datasets",
    "--data-dir",
    "--montage",
    "--eog",
    "--subjects",
    "--cache-dir",
)


def read_queue(path: str | None) -> list[tuple[str, str]]:
    if not path or not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            name, _, cmd = line.partition("\t")
            out.append((name, cmd))
    return out


def _opts(argv: list[str]) -> dict[str, list[str]]:
    out, key = {}, None
    for tok in argv:
        if tok.startswith("--"):
            key = tok
            out.setdefault(key, [])
        elif key is not None:
            out[key].append(tok)
    return out


def data_key(cmd: str) -> tuple | None:
    """Data setting of a run_unified.py command (None for any other command)."""
    argv = shlex.split(cmd)
    if len(argv) < 2 or not argv[1].endswith("run_unified.py"):
        return None
    o = _opts(argv[2:])
    return tuple((k, tuple(o[k])) for k in DATA_OPTS if k in o)


def prepare_name(key: tuple) -> str:
    return f"prepare_{hashlib.md5(repr(key).encode()).hexdigest()[:8]}"


def prepare_commands(main: list[tuple[str, str]], root: Path) -> list[tuple[str, str]]:
    """One --prepare-only command per distinct data setting of the queued run_unified.py steps."""
    seen, out = set(), []
    for _, cmd in main:
        key = data_key(cmd)
        if key is None or key in seen:
            continue
        seen.add(key)
        argv = shlex.split(cmd)
        h = prepare_name(key)[len("prepare_"):]
        args = [argv[0], argv[1]]
        for k, v in key:
            args += [k, *v]
        args += ["--prepare-only", "--out", str(root / "_prepare" / h)]
        out.append((prepare_name(key), shlex.join(args)))
    return out


SKIPPED = 125   # exit code written to status.tsv for steps skipped because their data failed


class Runner:
    def __init__(self, root: Path):
        self.root = root
        (root / "logs").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def run(self, name: str, cmd: str) -> int:
        t0 = datetime.now().strftime("%F %T")
        self.say(f"##### {name}  {t0}")
        with open(self.root / "logs" / f"{name}.log", "w") as fh:
            rc = subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT).returncode
        t1 = datetime.now().strftime("%F %T")
        with self.lock:
            with open(self.root / "status.tsv", "a") as fh:
                fh.write(f"{name}\t{t0}\t{t1}\t{rc}\n")
        self.say(f"##### {name} {'done' if rc == 0 else f'FAILED (exit {rc}, continuing)'}  {t1}")
        return rc

    def skip(self, name: str, why: str, rc: int = SKIPPED) -> int:
        """Record a step that was not started (in status.tsv like a failure, own exit code)."""
        t = datetime.now().strftime("%F %T")
        with self.lock:
            with open(self.root / "status.tsv", "a") as fh:
                fh.write(f"{name}\t{t}\t{t}\t{rc}\n")
        self.say(f"##### {name} SKIPPED ({why})")
        return rc

    def say(self, msg: str) -> None:
        with self.lock:
            print(msg, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--jobs", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--main")
    ap.add_argument("--post")
    ap.add_argument("--no-prepare", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    runner = Runner(root)
    main_q, post_q = read_queue(a.main), read_queue(a.post)
    t = time.time()
    failed = set()
    if not a.no_prepare:
        for name, cmd in prepare_commands(main_q, root):
            if runner.run(name, cmd) != 0:
                failed.add(name)

    def run_main(name_cmd):
        # a step whose data could not be prepared would rebuild the same cache in every parallel
        # process (and most likely fail the same way): skip it, it is listed in status.tsv
        name, cmd = name_cmd
        key = data_key(cmd)
        if key is not None and prepare_name(key) in failed:
            return runner.skip(name, f"data preparation {prepare_name(key)} failed")
        return runner.run(name, cmd)

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        rcs = list(ex.map(run_main, main_q))
    rcs += [runner.run(name, cmd) for name, cmd in post_q]
    runner.say(
        f"##### queue: {len(main_q)} runs ({a.jobs} at a time) + {len(post_q)} post steps in "
        f"{(time.time() - t) / 60:.1f} min, {sum(rc != 0 for rc in rcs)} failed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
