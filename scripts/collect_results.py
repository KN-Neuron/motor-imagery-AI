"""Collect every result of a run directory (e.g. results/paper) into one SQLite file plus an index.

    python scripts/collect_results.py --root results/paper

Writes ROOT/all_results.sqlite and ROOT/INDEX.md. Nothing under ROOT is changed or removed; the
CSV files stay the source of truth and the database can be rebuilt at any time (the night script
runs this as its last step, and again after every restart).

Tables:
* one table per CSV file name (``per_subject``, ``per_trial``, ``summary``, ``verdict``, ...):
  every CSV with that name anywhere under ROOT, stacked, with ``source_run`` (first directory under ROOT)
  and ``source_path`` (relative to ROOT) columns. Per-epoch curves of deep models (``<run>/history/*.csv``)
  go to one ``history`` table. Resumable parts (``<run>/parts``), the queue and the data-preparation
  runs are skipped: per_subject / per_trial already hold the same rows.
* ``runs``: one row per ``run_meta.json`` (flattened arguments, protocol, provenance) plus the raw
  JSON;
* ``status``: ROOT/status.tsv (step, start, end, exit code; ``step@retryN`` = later attempt);
* ``models``: every saved model file (``parts/*/<label>_folds/models``) with run, label, unit
  (fold/subject and seed), format and size; load one with torch.load or joblib.load;
* ``files``: every file under ROOT with size and modification time, and the text of .md, .txt,
  .json and .log files up to 2 MB (reports, run.log, environment).

Read it with pandas:  pd.read_sql("select * from summary", sqlite3.connect("results/paper/all_results.sqlite"))
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

SKIP_DIRS = {"parts", "_prepare", "queue"}
TEXT_EXT = {".md", ".txt", ".json", ".log", ".tsv", ".yaml", ".yml"}
MAX_TEXT = 2 * 1024 * 1024


def table_name(stem: str) -> str:
    t = re.sub(r"[^A-Za-z0-9_]", "_", stem).strip("_").lower() or "table"
    return f"t_{t}" if t[0].isdigit() else t


def walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            yield Path(dirpath) / fn


def run_of(rel: Path) -> str:
    return rel.parts[0] if len(rel.parts) > 1 else ""


def read_csv(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return None


def flat(d, prefix="") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, f"{key}."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v, default=str)
        else:
            out[key] = v
    return out


def collect(root: Path, out: Path | None = None) -> dict[str, int]:
    root = Path(root)
    out = Path(out or root / "all_results.sqlite")
    tmp = out.with_suffix(".sqlite.tmp")
    tmp.unlink(missing_ok=True)
    csvs: dict[str, list[Path]] = defaultdict(list)
    files, runs = [], []
    for p in walk(root):
        rel = p.relative_to(root)
        if p.resolve() in (out.resolve(), tmp.resolve()) or p.name == "INDEX.md" and len(rel.parts) == 1:
            continue
        st = p.stat()
        text = None
        if p.suffix in TEXT_EXT and st.st_size <= MAX_TEXT:
            text = p.read_text(errors="replace")
        files.append(dict(path=str(rel), run=run_of(rel), size=st.st_size,
                          mtime=datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                          text=text))
        if p.suffix == ".csv":
            name = "history" if rel.parent.name == "history" else table_name(p.stem)
            csvs[name].append(p)
        elif p.name == "run_meta.json":
            try:
                meta = json.loads(text if text is not None else p.read_text())
            except json.JSONDecodeError:
                continue
            runs.append({"run": run_of(rel), "path": str(rel), **flat(meta), "raw_json": json.dumps(meta)})
    models = []
    for p in sorted(root.glob("*/parts/*/*_folds/models/*")):
        if p.suffix not in (".pt", ".joblib"):
            continue
        rel = p.relative_to(root)
        label = p.parent.parent.name[: -len("_folds")]
        m = re.match(r"(.+)_seed(\d+)$", p.stem)
        models.append(dict(run=rel.parts[0], label=label, unit=m.group(1) if m else p.stem,
                           seed=int(m.group(2)) if m else None, format=p.suffix[1:],
                           size=p.stat().st_size, path=str(rel)))

    counts = {}
    with sqlite3.connect(tmp) as con:
        for name, paths in sorted(csvs.items()):
            frames = []
            for p in paths:
                df = read_csv(p)
                if df is None:
                    continue
                rel = p.relative_to(root)
                df.insert(0, "source_path", str(rel))
                df.insert(0, "source_run", run_of(rel))
                frames.append(df)
            if frames:
                df = pd.concat(frames, ignore_index=True, sort=False)
                df.to_sql(name, con, index=False, chunksize=50_000)
                counts[name] = len(df)
        extra = {"runs": pd.DataFrame(runs), "models": pd.DataFrame(models), "files": pd.DataFrame(files)}
        st = root / "status.tsv"
        if st.exists():
            extra["status"] = pd.read_csv(st, sep="\t", names=["step", "start", "end", "rc"])
        for name, df in extra.items():
            if name in counts:   # a CSV with the same name: keep both
                name = f"{name}_meta"
            if len(df):
                df.to_sql(name, con, index=False, chunksize=50_000)
                counts[name] = len(df)
    os.replace(tmp, out)
    write_index(root, out, counts)
    return counts


def write_index(root: Path, db: Path, counts: dict[str, int]) -> None:
    con = sqlite3.connect(db)
    lines = [f"# Results in {root}", "",
             f"Collected {datetime.now():%Y-%m-%d %H:%M} by `scripts/collect_results.py` into "
             f"`{db.name}` ({db.stat().st_size / 1e6:.1f} MB). The CSV files under each run stay the "
             "source; rebuild with `python scripts/collect_results.py --root " + str(root) + "`.", "",
             "```python", "import sqlite3, pandas as pd",
             f'con = sqlite3.connect("{db}")',
             'pd.read_sql("select * from summary", con)', "```", "",
             "| table | rows | columns |", "|---|---|---|"]
    for name, n in counts.items():
        cols = [r[1] for r in con.execute(f'pragma table_info("{name}")')]
        shown = ", ".join(cols[:14]) + (f", ... ({len(cols)} columns)" if len(cols) > 14 else "")
        lines.append(f"| `{name}` | {n} | {shown} |")
    if "status" in counts:
        s = pd.read_sql("select * from status", con)
        s["base"] = s.step.str.split("@").str[0]
        last = s.groupby("base", sort=False).tail(1)
        bad = list(last.base[last.rc != 0])
        lines += ["", f"Steps: {last.base.nunique()}, failed (last attempt): {bad or 'none'}"]
    con.close()
    (root / "INDEX.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", help="default ROOT/all_results.sqlite")
    a = ap.parse_args(argv)
    counts = collect(Path(a.root), a.out)
    print(f"{len(counts)} tables, {sum(counts.values())} rows -> {a.out or Path(a.root) / 'all_results.sqlite'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
