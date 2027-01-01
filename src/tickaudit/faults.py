"""The 18 kinds of known fault, planted in copies of real days, and where they are.

The benchmark scores the kit against the truth file, so the truth is taken from what
was really changed, never from what was meant to be.
"""

import random
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tickaudit.days import (
    UnreadableFile,
    _contents,
    _find,
    _inside,
    _linked_folders,
    _read_trades,
    _stems,
)
from tickaudit.rules import infer_step
from tickaudit.units import DAY_US, SCALE

_SHIFT_US = 2_000_000
_REPLAY_BACK = 200
# Tries at finding a place for one fault before giving up.
_TRIES = 10_000
# Windows, to an account without the right to make links.
_MAY_NOT_LINK = 1314
# Where each changed value sits on a line: id,price,qty,quote,time,maker,best
_FIELD = {"price": 1, "qty": 2, "quote": 3, "time": 4, "maker": 5}
# The reader takes all of these for a boolean.
_FLIPPED = {b"true": b"false", b"True": b"False", b"TRUE": b"FALSE", b"1": b"0"}
_FLIPPED |= {after: before for before, after in _FLIPPED.items()}

_COLUMNS = ["fault_id", "kind", "pair", "day", "first_row", "last_row"]


@dataclass
class _Clean:
    """One pair-day as published, and what a fault may take from elsewhere."""

    price: np.ndarray
    qty: np.ndarray
    quote: np.ndarray
    time: np.ndarray
    us: np.ndarray
    maker: np.ndarray
    step: int  # of the price
    others: list[pd.DataFrame]  # the trades of the other pairs, the same day


# For each row it touches, the values a fault gives it, or how many `copies` of the
# row the faulted file holds. Empty: the fault cannot be made at this place.
Changes = dict[int, dict]


@dataclass(frozen=True)
class Kind:
    name: str
    length: int  # rows of the original it works on
    reproduced_by: frozenset[tuple[str, str]]  # generic edits, as (operation, field)
    change: Callable[[_Clean, range, random.Random], Changes]


def _pick(rng: random.Random, n: int) -> int:
    """A number from 0 to n-1. Python promises the same `random()` in every version,
    and promises nothing of the sort for `randrange` or `choice`.
    """
    return int(rng.random() * n)


def _generator(seed: int, pair: str, day: str) -> random.Random:
    """One per pair-day, so that its faults do not depend on which others are planted."""
    return random.Random(f"{seed}/{pair}/{day}")


def _half_up(value: int, unit: int) -> int:
    """`value / unit` to the nearest whole number, halves upwards."""
    return (value + unit // 2) // unit


def _moved(clean: _Clean, row: int, steps: int, rng: random.Random) -> Changes:
    price, move = int(clean.price[row]), steps * clean.step
    if price > move and _pick(rng, 2):
        move = -move
    return {row: {"price": price + move}}


def _offset(clean, rows, rng):
    return _moved(clean, rows[0], 3 + _pick(rng, 18), rng)


def _nudge(clean, rows, rng):
    return _moved(clean, rows[0], 1, rng)


def _price_scale(clean, rows, rng):
    price = int(clean.price[rows[0]])
    new = price * 10 if _pick(rng, 2) else _half_up(price, 10)
    return {rows[0]: {"price": new}} if new > 0 else {}


def _coarse(clean, rows, rng):
    unit = 10 * clean.step
    new = {row: {"price": _half_up(int(clean.price[row]), unit) * unit} for row in rows}
    # A price rounded away to zero would be another kind of fault.
    return new if all(values["price"] for values in new.values()) else {}


def _special(clean, rows, rng):
    price = int(clean.price[rows[0]])
    values = (0, 9_999_999 * SCALE // 100, SCALE // 100)  # 0, 99999.99 and 0.01
    values = [value for value in values if value != price]
    return {rows[0]: {"price": values[_pick(rng, len(values))]}}


def _qty_scale(clean, rows, rng):
    return {rows[0]: {"qty": int(clean.qty[rows[0]]) * (10, 100, 1000)[_pick(rng, 3)]}}


def _qty_zero(clean, rows, rng):
    return {rows[0]: {"qty": 0}}


def _side_flip(clean, rows, rng):
    return {rows[0]: {"maker": not clean.maker[rows[0]]}}


def _swap(clean, rows, rng):
    row = rows[0]
    return {row: {"price": int(clean.qty[row]), "qty": int(clean.price[row])}}


def _quote_wrong(clean, rows, rng):
    return {rows[0]: {"quote": _half_up(int(clean.quote[rows[0]]) * 101, 100)}}


def _stale(clean, rows, rng):
    return {row: {"price": int(clean.price[rows[0]])} for row in rows}


def _interpolated(clean, rows, rng):
    first, last = int(clean.price[rows[0]]), int(clean.price[rows[-1]])
    gaps = len(rows) - 1
    # The line is (first * gaps + (last - first) * i) / gaps; the ends stay as they are.
    return {
        row: {
            "price": _half_up(first * gaps + (last - first) * i, gaps * clean.step)
            * clean.step
        }
        for i, row in enumerate(rows[1:-1], 1)
    }


def _foreign(clean, rows, rng):
    other = clean.others[_pick(rng, len(clean.others))]
    start = int(np.searchsorted(other["us"].to_numpy(), clean.us[rows[0]]))
    start = min(start, len(other) - len(rows))
    taken = other.iloc[start : start + len(rows)]
    return {
        row: {"price": price, "qty": qty}
        for row, price, qty in zip(rows, taken["price"].tolist(), taken["qty"].tolist())
    }


def _time_shift(clean, rows, rng):
    us = clean.us[rows.start : rows.stop]
    end = (us[0] // DAY_US + 1) * DAY_US
    if us.max() + _SHIFT_US >= end:
        return {}
    # Two seconds in the file's own unit, microseconds or milliseconds.
    shift = _SHIFT_US if clean.time[rows[0]] == us[0] else _SHIFT_US // 1000
    return {row: {"time": int(clean.time[row]) + shift} for row in rows}


def _time_copied(clean, rows, rng):
    return {row: {"time": int(clean.time[rows[0]])} for row in rows}


def _replay(clean, rows, rng):
    return {
        row: {
            "price": int(clean.price[row - _REPLAY_BACK]),
            "qty": int(clean.qty[row - _REPLAY_BACK]),
            "maker": bool(clean.maker[row - _REPLAY_BACK]),
        }
        for row in rows
    }


def _deleted(clean, rows, rng):
    return {row: {"copies": 0} for row in rows}


def _duplicated(clean, rows, rng):
    return {rows[0]: {"copies": 2}}


def _kinds() -> dict[str, Kind]:
    price = (("offset", "price"), ("copy", "price"))
    scale_qty = ("scale", "qty")
    table = (
        ("price_offset", 1, price, _offset),
        ("price_nudge", 1, price, _nudge),
        ("price_scale", 1, [("scale", "price")], _price_scale),
        ("price_coarse", 20, price, _coarse),
        ("price_special", 1, [("zero", "price"), ("scale", "price")], _special),
        ("qty_scale", 1, [scale_qty], _qty_scale),
        ("qty_zero", 1, [("zero", "qty")], _qty_zero),
        ("side_flip", 1, [("flip", "side")], _side_flip),
        ("price_qty_swap", 1, [("swap", "price_qty")], _swap),
        ("quote_wrong", 1, [], _quote_wrong),
        ("stale_price", 20, price, _stale),
        ("interpolated", 20, price, _interpolated),
        ("foreign_rows", 20, [("scale", "price"), scale_qty], _foreign),
        ("time_shift", 50, [("shift", "time")], _time_shift),
        ("time_copied", 50, [("copy", "time")], _time_copied),
        ("replay", 20, [("copy", "price"), ("copy", "qty"), ("offset", "price")], _replay),
        ("deleted", 20, [], _deleted),
        ("duplicated", 1, [], _duplicated),
    )
    return {
        name: Kind(name, length, frozenset(edits), change)
        for name, length, edits, change in table
    }


KINDS = _kinds()


def _real(clean: _Clean, changes: Changes) -> Changes:
    """Only what differs from the original, with the quote amount recomputed.

    Empty also where an amount would not fit int64, which the reader refuses.
    """
    real = {}
    for row, values in changes.items():
        if "copies" not in values:
            values = {
                name: value
                for name, value in values.items()
                if value != getattr(clean, name)[row]
            }
            if not values:
                continue
            if "price" in values or "qty" in values:
                price = values.get("price", int(clean.price[row]))
                qty = values.get("qty", int(clean.qty[row]))
                # Left alone on a swap, whose product is the same.
                quote = _half_up(price * qty, SCALE)
                if quote != clean.quote[row]:
                    values["quote"] = quote
            if any(values.get(name, 0) >= 2**63 for name in ("price", "qty", "quote")):
                return {}
        real[row] = values
    return real


def _least_rows(per_kind: int, spacing: int) -> int:
    """The rows a day needs for places to be found by trying at random.

    Half as much again as the faults and the spaces between them take, so that the
    tries do not run out, and room for a replay to reach back.
    """
    taken = sum(
        kind.length + spacing + (2 if kind.change is _deleted else 0)
        for kind in KINDS.values()
    )
    longest = max(kind.length for kind in KINDS.values())
    return per_kind * taken * 3 // 2 + _REPLAY_BACK + longest


def _place(
    clean: _Clean, name: str, per_kind: int, spacing: int, rng: random.Random
) -> list[tuple[str, int, Changes]]:
    """(kind, its first original row, its changes) for every fault of one pair-day."""
    n = len(clean.price)
    least = _least_rows(per_kind, spacing)
    if n < least:
        raise ValueError(f"{name}: {n} rows, too short; planting needs at least {least}")
    taken = []  # first and last original row of each place
    placed = []
    # The longest first, while there is most room.
    for kind in sorted(KINDS.values(), key=lambda kind: -kind.length):
        # A deletion also needs the rows on both sides, where its truth is.
        beside = 1 if kind.change is _deleted else 0
        lowest = _REPLAY_BACK if kind.change is _replay else beside
        highest = n - kind.length - beside
        for _ in range(per_kind):
            for _ in range(_TRIES):
                start = lowest + _pick(rng, highest - lowest + 1)
                first, last = start - beside, start + kind.length - 1 + beside
                # Rows in between only ever grow in number: no deletion lies there.
                if any(first - b <= spacing and a - last <= spacing for a, b in taken):
                    continue
                rows = range(start, start + kind.length)
                changes = _real(clean, kind.change(clean, rows, rng))
                if changes:
                    break
            else:
                raise ValueError(
                    f"{name}: no place found for {kind.name} in {_TRIES} tries; the "
                    "rows may already look like the fault, as on a day of one price"
                )
            taken.append((first, last))
            placed.append((kind.name, start, changes))
    return placed


def _spans(
    n: int, placed: list[tuple[str, int, Changes]]
) -> list[tuple[str, int, int]]:
    """(kind, first_row, last_row) of each fault, as positions in the faulted file."""
    copies = np.ones(n, np.int64)
    for _, _, changes in placed:
        for row, values in changes.items():
            copies[row] = values.get("copies", 1)
    # The position of each original row, or of the next row kept if it is removed.
    position = np.cumsum(copies) - copies
    spans = []
    for kind, start, changes in placed:
        if KINDS[kind].change is _deleted:  # the two rows beside the hole
            first = int(position[start - 1])
            last = first + 1
        else:
            first = int(position[min(changes)])
            last = int(position[max(changes)] + copies[max(changes)] - 1)
        spans.append((kind, first, last))
    return spans


def _edited(line: bytes, values: dict) -> bytes:
    """The line with these values; its other fields and its end as they were."""
    body = line.rstrip(b"\r\n")
    fields = body.split(b",")
    for name, value in values.items():
        at = _FIELD[name]
        if name == "maker":
            fields[at] = _FLIPPED[fields[at]]
        elif name == "time":
            fields[at] = str(value).encode()
        else:
            fields[at] = "{}.{:08d}".format(*divmod(value, SCALE)).encode()
    return b",".join(fields) + line[len(body) :]


def _write(source: Path, target: Path, rows: int, changes: Changes) -> None:
    """A copy of `source` as plain CSV, every untouched line byte for byte."""
    data = _contents(source)
    ends = np.flatnonzero(np.frombuffer(data, np.uint8) == ord("\n")) + 1
    starts = np.concatenate(([0], ends))
    if starts[-1] != len(data):  # no line end after the last row
        starts = np.append(starts, len(data))
    if len(starts) - 1 != rows:  # the reader skips blank lines
        raise ValueError(f"{source.name}: blank lines, so rows and lines do not match")
    text = memoryview(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as file:
        done = 0
        for row in sorted(changes):
            start, end = int(starts[row]), int(starts[row + 1])
            file.write(text[done:start])
            values = dict(changes[row])
            copies = values.pop("copies", 1)
            if copies:
                line = _edited(data[start:end], values)
                for _ in range(copies - 1):
                    file.write(line if line.endswith(b"\n") else line + b"\n")
                file.write(line)
            done = end
        file.write(text[done:])


def _check_out(root: Path, out: Path) -> Path:
    """`out` with links and `..` resolved, which is what every check and write uses.

    Nothing may be written over the source, so it must be new or empty, and neither
    inside the source's data, linked folders included, nor around it.
    """
    real = out.resolve()
    folders = [root, *_linked_folders(root)]
    if any(f.exists() and _inside(real, f) for f in folders) or (
        real.exists() and _inside(root, real)
    ):
        raise ValueError(f"out ({out}) and the source folder must not hold one another")
    if real.exists() and (not real.is_dir() or any(real.iterdir())):
        raise ValueError(f"out ({out}) exists and is not an empty folder")
    return real


def _link(link: Path, target: Path) -> None:
    """`link` pointing to `target`, or a copy where Windows lets this account make none."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target)
    except OSError as error:
        if getattr(error, "winerror", None) != _MAY_NOT_LINK:
            raise
        shutil.copyfile(target, link)


def _views(root: Path, pair: str, day: str) -> list[Path | None]:
    """The trades, aggTrades and klines files of one pair-day."""
    return list(map(_find, _stems(root, pair, day)))


def _plant_day(
    root: Path, out: Path, pairs: list[str], day: str, per_kind: int, spacing: int,
    seed: int,
) -> list[tuple[str, str, str, int, int]]:
    """Plant and write the pairs of one day; (kind, pair, day, first_row, last_row)."""
    # Only the trades: the other views are linked, so they are never read.
    data = {pair: _read_trades(_views(root, pair, day)[0]) for pair in pairs}
    truth = []
    for pair in pairs:
        trades = data[pair]
        clean = _Clean(
            **{
                name: trades[name].to_numpy()
                for name in ("price", "qty", "quote", "time", "us", "maker")
            },
            step=infer_step(trades["price"].to_numpy()) or 1,
            others=[data[other] for other in pairs if other != pair],
        )
        rng = _generator(seed, pair, day)
        placed = _place(clean, f"{pair} {day}", per_kind, spacing, rng)

        source, *views = _views(root, pair, day)
        changes = {row: v for _, _, some in placed for row, v in some.items()}
        target = out / source.relative_to(root).with_suffix(".csv")
        _write(source, target, len(trades), changes)
        for view in filter(None, views):
            _link(out / view.relative_to(root), view.resolve())
        truth += [
            (kind, pair, day, first, last)
            for kind, first, last in _spans(len(trades), placed)
        ]
    return truth


def plant(
    root: Path, out: Path, pairs, days, per_kind=10, spacing=100, seed=0
) -> pd.DataFrame:
    """Copy these pair-days of `root` into `out` with faults planted in the trades.

    Each pair-day gets `per_kind` faults of every kind, at least `spacing` rows apart.
    The other two views are linked, and copied only where Windows allows no links.
    Returns the truth and saves it as `out/truth.csv`, written last: an `out` without it
    is not complete. ValueError if `out` could harm the source, a pair-day is absent, or
    a day is too short.
    """
    root = Path(root)
    pairs, days = sorted(set(pairs)), sorted(set(days))
    out = _check_out(root, Path(out))
    if len(pairs) < 2:
        raise ValueError("foreign rows need at least two pairs")
    for day in days:
        for pair in pairs:
            if _views(root, pair, day)[0] is None:
                raise ValueError(f"{pair} {day}: there is no trades file")
    out.mkdir(parents=True, exist_ok=True)
    truth = []
    try:
        for day in days:
            truth += _plant_day(root, out, pairs, day, per_kind, spacing, seed)
    except (ValueError, OSError, UnreadableFile) as error:
        if not any(out.iterdir()):
            raise
        raise ValueError(f"{error}; {out} is incomplete and has to be emptied") from error
    truth.sort(key=lambda fault: (fault[1], fault[2], fault[3]))
    table = pd.DataFrame(
        [(fault_id, *fault) for fault_id, fault in enumerate(truth)], columns=_COLUMNS
    )
    table.to_csv(out / "truth.csv", index=False)
    return table
