"""Running the rules over every pair-day of a folder, each in its own process, and the
learned detector over the trades files of the days that could be audited.
"""

import importlib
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
import pandas as pd

from tickaudit import windows
from tickaudit.crossfile import CROSS
from tickaudit.days import PairDay, UnreadableFile, _find, _read_trades, find_days, read_day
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


class Refused(Exception):
    """Why the learned part cannot be run. What the rules found stands."""


def cannot_learn(audits: list[DayAudit]) -> str | None:
    """Why there are too few days to learn from, or None."""
    calendar = {audit.day for audit in audits if audit.error is None}
    if len(calendar) >= 2:
        return None
    return (
        "two days are needed for learning, so that no day is scored by a model that "
        f"saw it, and the number of days that could be audited is {len(calendar)}"
    )


# sklearn first: LightGBM imports it too, and a failure there would be put on LightGBM.
_LIBRARIES = {
    "sklearn.ensemble": "scikit-learn",
    "sklearn.metrics": "scikit-learn",
    "lightgbm": "lightgbm",
}


def _load_libraries() -> None:
    """Import what learning needs, or raise `Refused` saying what to do.

    The library's own message is left out: it holds whole paths.
    """
    for module, package in _LIBRARIES.items():
        try:
            importlib.import_module(module)
        except (ImportError, OSError) as error:
            missing = (getattr(error, "name", None) or "").split(".")[0]
            if isinstance(error, ModuleNotFoundError) and missing:
                missing = {"sklearn": "scikit-learn"}.get(missing, missing)
                said = f"the package {missing} is not installed: install {missing}"
            else:
                said = f"the package {package} is installed but could not be loaded: "
                if package == "lightgbm":
                    said += (
                        "it needs the OpenMP library (on a Mac, libomp), so install "
                        "that, or reinstall lightgbm"
                    )
                else:
                    said += f"reinstall {package}"
            raise Refused(f"learning cannot start, as {said}")


def _trades_only(root: Path, pair: str, day: str) -> PairDay:
    stem = Path(root) / "spot" / "daily" / "trades" / pair / f"{pair}-trades-{day}"
    path = _find(stem)
    if path is None:
        raise UnreadableFile(
            stem.with_name(f"{stem.name}.zip"), "the trades file is no longer there"
        )
    return PairDay(pair, day, _read_trades(path), None, None)


def _said(name: str, value: float) -> str:
    # "other rows on the same side" ends much the same and is a count.
    if name.endswith(" is on the same side"):
        return f"{name} = {'yes' if value else 'no'}"
    # Added zero turns -0 into 0.
    return f"{name} = " + f"{round(float(value), 2) + 0.0:.2f}".rstrip("0").rstrip(".")


def _reasons(day: PairDay, rows: np.ndarray, fold: list) -> list[str]:
    """For each row, the three features that raised its score most, with their values.

    A feature's share is LightGBM's contribution, averaged over the fold's models.
    """
    from tickaudit import detector

    if not len(rows):
        return []
    step = detector.price_step(fold[0].steps, day)
    x, names = windows.features(windows.take(day.trades, rows), step)
    # The last column of the contributions is the base value, not a feature.
    shares = sum(model.booster.predict(x, pred_contrib=True) for model in fold)[:, :-1]
    out = []
    for values, share in zip(x, shares):
        largest = np.argsort(-share, kind="stable")[:3]
        out.append("; ".join(_said(names[i], values[i]) for i in largest if share[i] > 0))
    return out


def read_days(root: Path, audits: list[DayAudit]) -> list[PairDay]:
    """The trades of the pair-days of `audits` that could be audited."""
    return [_trades_only(root, a.pair, a.day) for a in audits if a.error is None]


@dataclass
class Fitted:
    """What learning holds: the days, their rows that pass the single-file rules, and
    the detector's models by held-out calendar day.
    """

    days: list[PairDay]
    clean: dict[tuple[str, str], np.ndarray]
    models: dict[str, list]


def fit_days(days: list[PairDay]) -> Fitted:
    """The detector's models over these days. Raises `Refused` where too few rows pass
    the rules.
    """
    from tickaudit import detector

    clean = {(day.pair, day.day): detector.clean_rows(day) for day in days}
    try:
        models = detector.fit_folds(days, clean=clean)
    except ValueError as error:
        raise Refused(str(error))
    return Fitted(days, clean, models)


def learn(
    root: Path, audits: list[DayAudit], eligible=None, fitted: Fitted | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The learned detector's leads (pair, day, row, id, score, reasons) and the day
    scores, over the pair-days of `audits` that could be audited.

    `eligible` holds, by (pair, day), which rows can become leads; by default those
    that no rule flagged. With `fitted`, from `fit_days` on the same days, nothing is
    read or fitted again. Raises `Refused` where there is too little to learn from or a
    learning library cannot be imported, and `UnreadableFile` for a trades file that
    cannot be read any more.
    """
    if why := cannot_learn(audits):
        raise Refused(why)
    # Here and not at the top: a plain audit neither loads nor needs LightGBM.
    _load_libraries()
    from tickaudit import daycheck, detector

    if eligible is None:
        eligible = {(a.pair, a.day): ~a.flagged for a in audits if a.error is None}
    if fitted is None:
        fitted = fit_days(read_days(root, audits))
    days, models = fitted.days, fitted.models
    scores = detector.score_folds(
        days,
        models=models,
        rows={key: np.flatnonzero(mask) for key, mask in eligible.items()},
    )
    found = []
    for day in days:
        key = day.pair, day.day
        rows = detector.leads(scores[key], eligible[key])
        ids = day.trades["id"].to_numpy()[rows]
        reasons = _reasons(day, rows, models[day.day])
        found += [
            (*key, row, trade, score, why)
            for row, trade, score, why in zip(rows, ids, scores[key][rows], reasons)
        ]
    columns = ["pair", "day", "row", "id", "score", "reasons"]
    return pd.DataFrame(found, columns=columns), daycheck.day_scores(days)
