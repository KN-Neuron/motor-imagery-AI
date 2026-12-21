"""
Readable, visual logging shared by loaders, evaluation and scripts.

Rule: every log line says which data it is about. The badge is ``[REAL DATA]``, ``[SYNTHETIC DATA]`` or
``[DATA SOURCE UNKNOWN]``. The environment variable ``MI_DATA_SOURCE`` (set by the test suite to
``synthetic``) overrides whatever an adapter declares, so synthetic files can never be reported as real.
Console output may use colour, boxes and progress bars when stdout is a TTY; the log file is always plain text.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

import pandas as pd

T = TypeVar("T")
SOURCES = ("real", "synthetic", "unknown")

_BADGES = {
    "real": "[REAL DATA]",
    "synthetic": "[SYNTHETIC DATA]",
    "unknown": "[DATA SOURCE UNKNOWN]",
}
_ANSI = {"real": "\033[32m", "synthetic": "\033[33m", "unknown": "\033[31m"}
_ANSI_RESET = "\033[0m"

_source: ContextVar[str] = ContextVar("mi_data_source", default="unknown")


def effective_source(declared: str | None) -> str:
    """``MI_DATA_SOURCE`` env var if set (must be one of SOURCES), else ``declared`` mapped to
    'real' | 'synthetic' | 'unknown' (anything else, e.g. 'UNSPECIFIED' or None, is 'unknown')."""
    env = os.environ.get("MI_DATA_SOURCE")
    if env is not None:
        if env not in SOURCES:
            raise ValueError(f"MI_DATA_SOURCE must be one of {SOURCES}, got {env!r}")
        return env
    if declared in ("real", "synthetic"):
        return declared
    return "unknown"


def data_badge(source: str) -> str:
    """'[REAL DATA]' | '[SYNTHETIC DATA]' | '[DATA SOURCE UNKNOWN]'; ValueError for anything else."""
    if source not in _BADGES:
        raise ValueError(f"unknown data source {source!r}, expected one of {SOURCES}")
    return _BADGES[source]


def set_data_source(source: str) -> None:
    """Set the source shown on every following log line (context-wide); ValueError if not in SOURCES."""
    if source not in SOURCES:
        raise ValueError(f"data source must be one of {SOURCES}, got {source!r}")
    _source.set(source)


class _BadgeFormatter(logging.Formatter):
    """Formats records as ``HH:MM:SS [BADGE] message``; ``colour`` adds ANSI colours to the badge.

    Every line of a (possibly multi-line) message gets the badge; lines that already contain a
    badge (``DATA]``) are left untouched, so no line is ever double-badged.
    """

    def __init__(self, *, colour: bool = False) -> None:
        super().__init__()
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, "%H:%M:%S")
        message = record.getMessage()
        source = effective_source(_source.get())
        badge = data_badge(source)
        if self.colour:
            badge = f"{_ANSI[source]}{badge}{_ANSI_RESET}"
        message = "\n".join(line if "DATA]" in line else f"{badge} {line}"
                            for line in message.split("\n"))
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        return f"{timestamp} {message}"


class _SkipRichRendered(logging.Filter):
    """Drops records already rendered visually on a TTY console (avoids double printing)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(record, "rich_rendered", False)


def setup_logging(out_dir: str | Path | None = None, *, level: int = logging.INFO) -> None:
    """Root logger: console handler (rich when stdout is a TTY, plain otherwise) and, when ``out_dir``
    is given, ``out_dir/run.log`` (plain text, no ANSI escapes, overwritten). Every record is formatted as
    ``HH:MM:SS [BADGE] message``. Calling it twice replaces the handlers (no duplicated lines)."""
    _source.set("unknown")
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

    tty = sys.stdout.isatty()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(_BadgeFormatter(colour=tty))
    console.addFilter(_SkipRichRendered())
    root.addHandler(console)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
        file_handler.setFormatter(_BadgeFormatter(colour=False))
        root.addHandler(file_handler)


def _tty() -> bool:
    return sys.stdout.isatty()


def banner(title: str, *, subtitle: str = "") -> None:
    """A clearly delimited section header that includes the data badge."""
    logger = logging.getLogger("src.logging_ui")
    badge = data_badge(effective_source(_source.get()))
    lines = [title, subtitle, badge] if subtitle else [title, badge]
    width = max(len(line) for line in lines) + 4
    box = ["+" + "-" * width + "+"]
    for line in lines:
        box.append("| " + line.ljust(width - 2) + " |")
    box.append("+" + "-" * width + "+")
    text = "\n".join(box)
    if _tty():
        from rich.console import Console
        from rich.panel import Panel

        Console().print(Panel(text, title=title, border_style="cyan"))
        logger.info(text, extra={"rich_rendered": True})
    else:
        logger.info(text)


def table(df: pd.DataFrame, title: str = "") -> None:
    """Log a DataFrame as an aligned table (every column name and value visible in the log file)."""
    logger = logging.getLogger("src.logging_ui")
    if _tty():
        from rich.console import Console
        from rich.table import Table

        rich_table = Table(title=title or None)
        for column in df.columns:
            rich_table.add_column(str(column))
        for _, row in df.iterrows():
            rich_table.add_row(*[str(value) for value in row])
        Console().print(rich_table)
        message = f"{title}\n{df.to_string(index=False)}" if title else df.to_string(index=False)
        logger.info(message, extra={"rich_rendered": True})
    else:
        message = f"{title}\n{df.to_string(index=False)}" if title else df.to_string(index=False)
        logger.info(message)


def progress(iterable: Iterable[T], *, total: int | None = None, desc: str = "") -> Iterator[T]:
    """Yield the items of ``iterable``. TTY: a live progress bar with ETA. Otherwise: log lines at start,
    roughly every 10% and at the end, each with ``desc``, percentage, elapsed time and ETA."""
    logger = logging.getLogger("src.logging_ui")
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = 0
    start = time.monotonic()

    if _tty():
        from rich.console import Console
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeRemainingColumn,
        )

        extra = {"rich_rendered": True}
        logger.info(f"{desc} start 0/{total} (0%)", extra=extra)
        with Progress(
            SpinnerColumn(),
            TextColumn(f"[bold]{desc}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=Console(),
        ) as live:
            task = live.add_task(desc, total=total or None)
            for item in iterable:
                yield item
                live.advance(task)
        elapsed = time.monotonic() - start
        logger.info(f"{desc} end {total}/{total} (100%) elapsed {elapsed:.0f}s ETA 0s", extra=extra)
        return

    logger.info(f"{desc} start 0/{total} (0%) elapsed 0s ETA --")
    last_percent = -1
    for index, item in enumerate(iterable, start=1):
        percent = int(index * 100 / total) if total else 100
        if percent >= last_percent + 10 or index == total:
            elapsed = time.monotonic() - start
            eta = elapsed / index * (total - index) if 0 < index < total else 0.0
            logger.info(f"{desc} {index}/{total} ({percent}%) elapsed {elapsed:.0f}s ETA {eta:.0f}s")
            last_percent = percent
        yield item
    elapsed = time.monotonic() - start
    logger.info(f"{desc} end {total}/{total} (100%) elapsed {elapsed:.0f}s ETA 0s")
