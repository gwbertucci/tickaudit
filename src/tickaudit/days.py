"""Reading pair-days from a folder in Binance's own layout."""

import errno
import os
import re
import stat
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import csv

# Columns as published; the files have no header line.
_TRADES = ["id", "price", "qty", "quote", "time", "maker", "best"]
_AGGS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "maker", "best"]
_CANDLES = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_volume", "taker_quote", "ignore",
]

# Read with scale 8, a decimal's unscaled value is already in units of 1e-8.
_AMOUNT = pa.decimal128(38, 8)

# Bytes looked at together when searching for exponents.
_SCAN = 1 << 22

# A median time below this is in milliseconds, otherwise in microseconds.
_MS_BELOW = 10**14

# Characters of an error's own text that are repeated. With the name of the file and the
# advice it fits in what the summary shows of a reason.
_QUOTED = 90


class UnreadableFile(Exception):
    """A file that is there but cannot be read, or a trades file that is not."""

    def __init__(self, path: Path, reason: str):
        super().__init__(path, reason)
        self.path = path
        self.reason = reason

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


@dataclass
class PairDay:
    pair: str
    day: str
    trades: pd.DataFrame
    aggs: pd.DataFrame | None
    candles: pd.DataFrame | None


def _error_text(error: Exception) -> str:
    """What an error says, in quotes where the text may repeat a file: on one line,
    control codes spelled out, and cut.
    """
    # The system's own words. The whole text of an OSError holds the whole path.
    if why := getattr(error, "strerror", None):
        return why
    text = repr(" ".join(str(error).split()))
    if len(text) <= _QUOTED:
        return text
    return f"{text[: _QUOTED - 4]}...{text[0]}"


def _stems(root: Path, pair: str, day: str) -> tuple[Path, Path, Path]:
    """The paths of a pair-day's trades, aggregated trades and candles, each without
    its `.zip` or `.csv`.
    """
    daily = Path(root) / "spot" / "daily"
    return (
        daily / "trades" / pair / f"{pair}-trades-{day}",
        daily / "aggTrades" / pair / f"{pair}-aggTrades-{day}",
        daily / "klines" / pair / "1m" / f"{pair}-1m-{day}",
    )


def _listed(root: Path, pair: str, view: int) -> set[tuple[str, str]]:
    """Every (pair, day) of `pair` with a file of this view, by its place in `_stems`."""
    stem = _stems(root, pair, "")[view]
    name = re.compile(rf"{re.escape(stem.name)}(\d{{4}}-\d{{2}}-\d{{2}})\.(zip|csv)")
    found = map(name.fullmatch, _entries(stem.parent))
    return {(pair, match[1]) for match in found if match}


def find_days(root: Path) -> list[tuple[str, str]]:
    """Every (pair, day) that has a trades file, sorted. Other entries are ignored.

    A trades folder that is there but cannot be listed raises UnreadableFile: the
    days left out could not be named.
    """
    pairs = _entries(Path(root) / "spot" / "daily" / "trades")
    return sorted(set().union(*(_listed(root, pair, 0) for pair in pairs)))


def without_trades(root: Path) -> list[tuple[str, str]]:
    """Every (pair, day) that has aggregated trades or candles and no trades file,
    sorted. A folder that cannot be listed raises UnreadableFile, unless the pair has a
    trades file: reading that day then says so.
    """
    having = set(find_days(root))
    found = set()
    for view, folder in ((1, "aggTrades"), (2, "klines")):
        for pair in _entries(Path(root) / "spot" / "daily" / folder):
            try:
                found |= _listed(root, pair, view)
            except UnreadableFile:
                if all(pair != other for other, _ in having):
                    raise
    return sorted(found - having)


def _entries(folder: Path) -> list[str]:
    """The names in `folder`; none if it is not there or is not a folder."""
    try:
        return os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as error:
        raise UnreadableFile(folder, f"cannot be listed: {error.strerror}")


def _inside(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or under it, with links resolved."""
    try:
        path = path.resolve()
    except RuntimeError:  # a loop of links, before Python 3.13
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
    # Compared as files, so that another spelling of the same folder is seen.
    return any(p.exists() and os.path.samefile(p, folder) for p in (path, *path.parents))


def _linked_folders(root: Path) -> list[Path]:
    """The folders of the data layout that are links: spot, daily, views and pairs."""
    daily = root / "spot" / "daily"
    layout = [root / "spot", daily]
    for view in ("trades", "aggTrades", "klines"):
        layout.append(daily / view)
        try:
            pairs = list((daily / view).iterdir())
        except OSError:  # its pair-days are reported as unreadable
            continue
        layout += pairs
        if view == "klines":
            layout += [pair / "1m" for pair in pairs]
    return [p for p in layout if os.path.islink(p) and os.path.isdir(p)]


def read_day(root: Path, pair: str, day: str) -> PairDay:
    """Read one pair-day. The trades file is required; the other two may be absent."""
    stem = _stems(root, pair, day)[0]
    trades, aggs, candles = map(_find, _stems(root, pair, day))
    if trades is None:
        missing = stem.with_name(f"{stem.name}.zip")
        raise UnreadableFile(missing, "there is no trades file, as .zip or .csv")
    return PairDay(
        pair,
        day,
        _read_trades(trades),
        _second(_read_aggs, aggs),
        _second(_read_candles, candles),
    )


def _second(read: Callable, path: Path | None) -> pd.DataFrame | None:
    """A file that an audit can do without, which a damaged one's reason says."""
    if path is None:
        return None
    try:
        return read(path)
    except UnreadableFile as error:
        advice = "(move this file away to audit the pair-day without it)"
        raise UnreadableFile(path, f"{error.reason} {advice}")


def _find(stem: Path) -> Path | None:
    for suffix in (".zip", ".csv"):
        path = stem.with_name(stem.name + suffix)
        # Not Path.is_file, which in some Python versions takes any error for absence.
        try:
            mode = os.stat(path).st_mode
        except FileNotFoundError:
            continue
        except OSError as error:
            raise UnreadableFile(path, f"cannot be looked for: {error.strerror}")
        if stat.S_ISREG(mode):
            return path
    return None


def _has_exponent(data: bytes) -> bool:
    """Whether an `e` or `E` is followed by a digit or a sign. `True` and `False` are not."""
    text = np.frombuffer(data, np.uint8)
    for start in range(0, len(text), _SCAN):
        block = text[start : start + _SCAN + 1]  # one over, to see across the edge
        after = block[1:][(block[:-1] | 32) == ord("e")]
        digit = (after >= ord("0")) & (after <= ord("9"))
        if (digit | (after == ord("+")) | (after == ord("-"))).any():
            return True
    return False


def _contents(path: Path) -> bytes:
    """The CSV text of a `.csv` file, or of the one file inside a `.zip`."""
    try:
        if path.suffix == ".csv":
            data = path.read_bytes()
        else:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                data = archive.read(names[0]) if len(names) == 1 else None
    except MemoryError:
        raise
    # Damage surfaces as many unrelated types (zlib, lzma, Unicode, struct ...).
    except Exception as error:
        raise UnreadableFile(
            path, f"cannot be opened, damaged or truncated: {_error_text(error)}"
        )
    if data is None:
        raise UnreadableFile(path, f"the zip holds {len(names)} files, not one")
    if not data:
        raise UnreadableFile(path, "the file is empty")
    if data[:1].isalpha():
        raise UnreadableFile(
            path,
            "the first line looks like a header; Binance spot files have none "
            "(futures files have one)",
        )
    if not data[:1].isdigit():
        raise UnreadableFile(path, "the first line does not start with a digit")
    # pyarrow's decimal parser misreads some exponents without an error.
    if _has_exponent(data):
        raise UnreadableFile(path, "exponent notation is not supported, and a number here uses it")
    return data


def _parse(path: Path, data: bytes, names: list[str], types: dict) -> pa.Table:
    """Every column, typed, so that a damaged line is refused. No value is rounded."""
    try:
        table = csv.read_csv(
            pa.py_buffer(data),
            read_options=csv.ReadOptions(column_names=names),
            # The files hold no quotes; a stray one must not join lines.
            parse_options=csv.ParseOptions(quote_char=False),
            convert_options=csv.ConvertOptions(column_types=types),
        )
    except pa.ArrowMemoryError:
        raise
    except pa.ArrowException as error:
        raise UnreadableFile(path, f"not the expected CSV: {_error_text(error)}")
    for name in names:
        if table[name].null_count:
            raise UnreadableFile(path, f"column {name} has empty values")
    return table


def _units(column: pa.ChunkedArray) -> np.ndarray:
    """A decimal column without nulls as int64 units of 1e-8."""
    out = np.empty(len(column), np.int64)
    start = 0
    for chunk in column.chunks:
        # Two little-endian 64-bit words per value, from the chunk's offset on.
        words = np.frombuffer(chunk.buffers()[1], np.int64)
        words = words[2 * chunk.offset : 2 * (chunk.offset + len(chunk))]
        low, high = words[0::2], words[1::2]
        if (high != low >> 63).any():
            raise ValueError("a value does not fit int64 units of 1e-8")
        out[start : start + len(chunk)] = low
        start += len(chunk)
    return out


def _amounts(path: Path, table: pa.Table, name: str) -> np.ndarray:
    try:
        return _units(table[name])
    except ValueError as error:
        raise UnreadableFile(path, f"column {name}: {error}")


def _microseconds(path: Path, time: np.ndarray) -> np.ndarray:
    if np.median(time) >= _MS_BELOW:
        return time.copy()
    most = (2**63 - 1) // 1000
    if (large := (time > most) | (time < -most)).any():
        raise UnreadableFile(
            path,
            f"the time {time[large][0]} is too large, in a file whose times are in "
            "milliseconds",
        )
    return time * 1000


def _read_trades(path: Path) -> pd.DataFrame:
    types = {
        "id": pa.int64(), "price": _AMOUNT, "qty": _AMOUNT, "quote": _AMOUNT,
        "time": pa.int64(), "maker": pa.bool_(), "best": pa.bool_(),
    }
    table = _parse(path, _contents(path), _TRADES, types)
    time = table["time"].to_numpy()
    return pd.DataFrame(
        {
            "id": table["id"].to_numpy(),
            **{n: _amounts(path, table, n) for n in ("price", "qty", "quote")},
            "time": time,
            "us": _microseconds(path, time),
            "maker": table["maker"].to_numpy(),
        }
    )


def _read_aggs(path: Path) -> pd.DataFrame:
    types = {
        "agg_id": pa.int64(), "price": _AMOUNT, "qty": _AMOUNT,
        "first_id": pa.int64(), "last_id": pa.int64(), "time": pa.int64(),
        "maker": pa.bool_(), "best": pa.bool_(),
    }
    table = _parse(path, _contents(path), _AGGS, types)
    time = table["time"].to_numpy()
    return pd.DataFrame(
        {
            "agg_id": table["agg_id"].to_numpy(),
            **{n: _amounts(path, table, n) for n in ("price", "qty")},
            "first_id": table["first_id"].to_numpy(),
            "last_id": table["last_id"].to_numpy(),
            "time": time,
            "us": _microseconds(path, time),
            "maker": table["maker"].to_numpy(),
        }
    )


def _read_candles(path: Path) -> pd.DataFrame:
    whole = ["open_time", "close_time", "count"]
    types = {name: pa.int64() if name in whole else _AMOUNT for name in _CANDLES}
    types["ignore"] = pa.float64()  # unused; any number will do
    table = _parse(path, _contents(path), _CANDLES, types)
    order = [
        "minute", "open", "high", "low", "close", "volume",
        "quote_volume", "count", "taker_volume", "taker_quote",
    ]
    columns = {n: _amounts(path, table, n) for n in order if n not in ("minute", "count")}
    columns["minute"] = _microseconds(path, table["open_time"].to_numpy()) // 60_000_000
    columns["count"] = table["count"].to_numpy()
    return pd.DataFrame({name: columns[name] for name in order})
