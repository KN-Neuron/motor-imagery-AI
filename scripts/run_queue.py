"""Run the queued steps of scripts/run_paper_night.sh in parallel (JOBS > 1).

    python scripts/run_queue.py --jobs 6 --root results/paper --main main.tsv --post post.tsv

Queue files: one step per line, ``name<TAB>shell command``. Order of work:
1. prepare: every distinct data setting of the queued run_unified.py commands is loaded once into
   the epoch cache (``--prepare-only``), one after another, so parallel runs never build the same
   cache;
2. main: training runs (run_unified.py, run_eog_control.py), ``--jobs`` at a time; tiny models leave
   a GPU mostly idle, so several processes share one card;
3. retry: training steps that failed get --retries more attempts, one at a time (a step that ran out
   of GPU memory next to others often fits alone; --resume keeps its finished (fold, seed) units);
4. post: comparisons and reports, one after another (they read the finished runs).
Preparation runs --prep-jobs settings at a time (different settings never share a cache file).
With --timings (status.tsv of an earlier run, e.g. the smoke run) the longest steps start first, so
one long step does not end up alone at the end of the night. Each job gets --threads CPU threads
(OMP/MKL/OpenBLAS/torch; default: CPU count / jobs), so parallel jobs do not oversubscribe the CPU.
--timeout (minutes) kills a step that hangs; it is then retried like a failed step.
Every step logs to ROOT/logs/<name>.log and appends (step, start, end, exit code) to
ROOT/status.tsv, like the serial night script. A failed step never stops the others; training steps
whose data preparation failed are skipped (exit code 125 in status.tsv).
"""

from __future__ import annotations

import argparse
import hashlib
import os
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
TIMEOUT = 124   # exit code written to status.tsv for steps killed by --timeout (as coreutils timeout)
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def job_env(threads: int | None) -> dict:
    """Environment of one job: CPU thread limits unless the caller already set them."""
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")   # step logs written as they happen (watchdog stall check)
    if threads:
        for k in THREAD_VARS:
            env.setdefault(k, str(threads))
    return env


def load_timings(path: str | None) -> dict[str, float]:
    """Step -> minutes from an earlier status.tsv (last successful attempt of each step)."""
    if not path or not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split("\t")
        if len(f) < 4 or f[3].strip() != "0":
            continue
        try:
            t0, t1 = (datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in f[1:3])
        except ValueError:
            continue
        out[f[0].split("@")[0]] = (t1 - t0).total_seconds() / 60
    return out


def longest_first(steps: list[tuple[str, str]], timings: dict[str, float]) -> list[tuple[str, str]]:
    """Known long steps first (stable for ties); steps without a timing keep their order after them."""
    if not timings:
        return steps
    return sorted(steps, key=lambda nc: -timings.get(nc[0], -1.0))


class Runner:
    def __init__(self, root: Path, threads: int | None = None, timeout: float | None = None):
        self.root = root
        self.env = job_env(threads)
        self.timeout = timeout * 60 if timeout else None
        (root / "logs").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def run(self, name: str, cmd: str) -> int:
        t0 = datetime.now().strftime("%F %T")
        self.say(f"##### {name}  {t0}")
        with open(self.root / "logs" / f"{name}.log", "w") as fh:
            # own process group, so a timeout kills the whole step (shell and python child)
            proc = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT,
                                    env=self.env, start_new_session=True)
            try:
                rc = proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, 9)
                proc.wait()
                fh.write(f"\n##### killed after {self.timeout / 60:.0f} min (--timeout)\n")
                rc = TIMEOUT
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
    ap.add_argument("--prep-jobs", type=int, default=1,
                    help="data settings prepared at a time (CPU and RAM bound)")
    ap.add_argument("--retries", type=int, default=0,
                    help="extra attempts for failed training steps, one at a time, after the rest")
    ap.add_argument("--timings", help="status.tsv of an earlier run: start the longest steps first")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads per job (default: CPU count // jobs; 0 = no limit)")
    ap.add_argument("--timeout", type=float, default=None, help="minutes after which a step is killed")
    a = ap.parse_args(argv)
    root = Path(a.root)
    threads = a.threads if a.threads is not None else max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    runner = Runner(root, threads=threads or None, timeout=a.timeout)
    main_q, post_q = read_queue(a.main), read_queue(a.post)
    main_q = longest_first(main_q, load_timings(a.timings))
    t = time.time()
    failed = set()
    if not a.no_prepare:
        prep = prepare_commands(main_q, root)
        prep_runner = Runner(root, threads=max(1, (os.cpu_count() or 1) // max(1, a.prep_jobs)),
                             timeout=a.timeout)
        with ThreadPoolExecutor(max_workers=max(1, a.prep_jobs)) as ex:
            for (name, _), rc in zip(prep, ex.map(lambda nc: prep_runner.run(*nc), prep)):
                if rc != 0:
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
    # retry failed (not skipped) training steps alone: no GPU neighbours, all CPU threads
    retry_runner = Runner(root, threads=None, timeout=a.timeout)
    for attempt in range(1, a.retries + 1):
        todo = [i for i, rc in enumerate(rcs) if rc not in (0, SKIPPED)]
        if not todo:
            break
        runner.say(f"##### retry {attempt}: {[main_q[i][0] for i in todo]}")
        for i in todo:
            name, cmd = main_q[i]
            rcs[i] = retry_runner.run(f"{name}@retry{attempt}", cmd)
    rcs += [runner.run(name, cmd) for name, cmd in post_q]
    runner.say(
        f"##### queue: {len(main_q)} runs ({a.jobs} at a time) + {len(post_q)} post steps in "
        f"{(time.time() - t) / 60:.1f} min, {sum(rc != 0 for rc in rcs)} failed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
