"""Running the rules over every pair-day of a folder, each in its own process."""

import multiprocessing
import os
import signal
import threading
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection, wait
from pathlib import Path

import numpy as np

from tickaudit.crossfile import CROSS
from tickaudit.days import UnreadableFile, _find, find_days, read_day
from tickaudit.result import RuleResult
from tickaudit.rules import SINGLE, flagged_rows

# The most spans kept for one rule on one pair-day. The counts stay whole.
MAX_SPANS = 100_000
WORKERS = 4

# The peak memory of one pair-day's process is estimated as
# BASE_BYTES + PEAK_PER_BYTE * (uncompressed size of its files).
# From the peak resident size of a fresh process auditing one real pair-day (Binance
# spot, macOS on arm64, 12.6 million trades down to 0.07 million): the imports alone
# take 94 MB, and the rest was 3.4 to 4.1 bytes per byte of file on the days with more
# than 100 MB, with all three files or with the trades file only, and up to 7 on the
# smallest, where the base covers it. Damage that gives millions of spans costs more
# (up to about 8 GB on the largest of those files) and is not in the estimate.
BASE_BYTES = 200_000_000
PEAK_PER_BYTE = 4

# Assumed where the system cannot say how much memory it has.
_MEMORY_IF_UNKNOWN = 8 * 2**30


@dataclass
class DayAudit:
    """What the rules found on one pair-day, or why there is nothing."""

    pair: str
    day: str
    rows: int
    results: list[RuleResult]
    error: str | None
    # Per rule, before the cut to MAX_SPANS: the number of spans and of rows in them.
    spans: dict[str, int] = field(default_factory=dict)
    covered: dict[str, int] = field(default_factory=dict)
    # Which rows of the trades file lie in a span of a failed rule.
    flagged: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    unreadable: bool = False  # the error is a file that cannot be read


def _audit_day(root: Path, pair: str, day: str) -> DayAudit:
    try:
        data = read_day(root, pair, day)
    except UnreadableFile as error:
        name = error.path.relative_to(root).as_posix()
        return DayAudit(pair, day, 0, [], f"{name}: {error.reason}", unreadable=True)
    rows = len(data.trades)
    audit = DayAudit(pair, day, rows, [], None, flagged=np.zeros(rows, bool))
    for name, rule in (SINGLE | CROSS).items():
        result = rule(data)
        # Counted and cut one rule at a time, so only one full list is ever held.
        covered = flagged_rows([replace(result, status="fail")], rows)
        if result.status == "fail":
            audit.flagged |= covered
        audit.spans[name] = len(result.spans)
        audit.covered[name] = int(np.count_nonzero(covered))
        if len(result.spans) > MAX_SPANS:
            result = replace(result, spans=result.spans.iloc[:MAX_SPANS].copy())
        audit.results.append(result)
    return audit


def _worker(
    audit_day: Callable, root: Path, pair: str, day: str, pipe: Connection
) -> None:
    try:
        audit = audit_day(root, pair, day)
    except Exception as error:
        # An OSError's own text holds the whole path.
        what = getattr(error, "strerror", None) or error
        audit = DayAudit(pair, day, 0, [], f"{type(error).__name__}: {what}")
    pipe.send(audit)


def _size(path: Path | None) -> int:
    """The size of a file, uncompressed, without reading it. 0 if it cannot be told."""
    if path is None:
        return 0
    try:
        if path.suffix == ".csv":
            return path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            return sum(entry.file_size for entry in archive.infolist())
    except Exception:  # a damaged file is reported when the day is read
        return 0


def _estimate(root: Path, pair: str, day: str) -> int:
    """The expected peak memory of auditing one pair-day, in bytes; 0 if unknown."""
    daily = Path(root) / "spot" / "daily"
    stems = (
        daily / "trades" / pair / f"{pair}-trades-{day}",
        daily / "aggTrades" / pair / f"{pair}-aggTrades-{day}",
        daily / "klines" / pair / "1m" / f"{pair}-1m-{day}",
    )
    try:
        files = [_find(stem) for stem in stems]
    except UnreadableFile:  # reported when the day is read
        return 0
    return BASE_BYTES + PEAK_PER_BYTE * sum(map(_size, files))


def _to_start(waiting: list[int], running: list[int], budget: int) -> list[int]:
    """Which of the `waiting` estimates to start now, as positions, first come first.

    At most WORKERS run, and together their estimates stay within `budget`. One over
    the budget runs, but only alone.
    """
    total, count, start = sum(running), len(running), []
    for i, estimate in enumerate(waiting):
        if count < WORKERS and (count == 0 or total + estimate <= budget):
            start.append(i)
            total += estimate
            count += 1
    return start


def _memory() -> int:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return _MEMORY_IF_UNKNOWN


@contextmanager
def _interrupts_ignored() -> Iterator[None]:
    """A process started inside ignores Ctrl-C from its first instruction.

    The terminal sends it to every process; only the parent answers, and stops the
    others. Only the main thread may change this, and elsewhere nothing is done.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def audit_folder(root: Path, pairs=None, days=None) -> list[DayAudit]:
    """Audit every pair-day under `root`, or those of `pairs` and `days`, sorted."""
    root = Path(root)
    waiting = [
        (_estimate(root, pair, day), pair, day)
        for pair, day in find_days(root)
        if (pairs is None or pair in pairs) and (days is None or day in days)
    ]
    waiting.sort(key=lambda job: -job[0])  # the largest first
    budget = _memory() // 2
    # One process per pair-day: one that dies takes no other day with it.
    context = multiprocessing.get_context("spawn")
    running = {}  # pipe -> (process, estimate, pair, day)
    done = []
    try:
        while waiting or running:
            start = _to_start(
                [job[0] for job in waiting], [job[1] for job in running.values()], budget
            )
            for i in reversed(start):
                estimate, pair, day = waiting.pop(i)
                ours, theirs = context.Pipe(duplex=False)
                process = context.Process(
                    target=_worker, args=(_audit_day, root, pair, day, theirs), daemon=True
                )
                with _interrupts_ignored():
                    process.start()
                theirs.close()  # so a dead worker reads as the end of the pipe
                running[ours] = process, estimate, pair, day
            for pipe in wait(list(running)):
                process, _, pair, day = running.pop(pipe)
                try:
                    audit = pipe.recv()
                except Exception:
                    audit = None
                pipe.close()
                process.join()
                if audit is None:
                    said = f"the worker process died (exit code {process.exitcode})"
                    audit = DayAudit(pair, day, 0, [], said)
                done.append(audit)
    finally:
        for process, *_ in running.values():
            process.terminate()
    return sorted(done, key=lambda audit: (audit.pair, audit.day))
