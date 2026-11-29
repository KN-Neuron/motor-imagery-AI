"""
Readable, visual logging shared by loaders, evaluation and scripts.

Rule: every log line says which data it is about. The badge is ``[REAL DATA]``, ``[SYNTHETIC DATA]`` or
``[DATA SOURCE UNKNOWN]``. The environment variable ``MI_DATA_SOURCE`` (set by the test suite to
``synthetic``) overrides whatever an adapter declares, so synthetic files can never be reported as real.
Console output may use colour, boxes and progress bars when stdout is a TTY; the log file is always plain text.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

import pandas as pd

T = TypeVar("T")
SOURCES = ("real", "synthetic", "unknown")


def effective_source(declared: str | None) -> str:
    """``MI_DATA_SOURCE`` env var if set (must be one of SOURCES), else ``declared`` mapped to
    'real' | 'synthetic' | 'unknown' (anything else, e.g. 'UNSPECIFIED' or None, is 'unknown')."""
    raise NotImplementedError


def data_badge(source: str) -> str:
    """'[REAL DATA]' | '[SYNTHETIC DATA]' | '[DATA SOURCE UNKNOWN]'; ValueError for anything else."""
    raise NotImplementedError


def set_data_source(source: str) -> None:
    """Set the source shown on every following log line (context-wide); ValueError if not in SOURCES."""
    raise NotImplementedError


def setup_logging(out_dir: str | Path | None = None, *, level: int = logging.INFO) -> None:
    """Root logger: console handler (rich when stdout is a TTY, plain otherwise) and, when ``out_dir``
    is given, ``out_dir/run.log`` (plain text, no ANSI escapes, overwritten). Every record is formatted as
    ``HH:MM:SS [BADGE] message``. Calling it twice replaces the handlers (no duplicated lines)."""
    raise NotImplementedError


def banner(title: str, *, subtitle: str = "") -> None:
    """A clearly delimited section header that includes the data badge."""
    raise NotImplementedError


def table(df: pd.DataFrame, title: str = "") -> None:
    """Log a DataFrame as an aligned table (every column name and value visible in the log file)."""
    raise NotImplementedError


def progress(iterable: Iterable[T], *, total: int | None = None, desc: str = "") -> Iterator[T]:
    """Yield the items of ``iterable``. TTY: a live progress bar with ETA. Otherwise: log lines at start,
    roughly every 10% and at the end, each with ``desc``, percentage, elapsed time and ETA."""
    raise NotImplementedError
