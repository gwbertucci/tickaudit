"""Downloading the benchmark days from Binance's public archive.

Each .zip is checked against the SHA-256 that Binance publishes beside it, and both are
kept as published. A file already there and verified is left alone, so a stopped run
resumes with the same command.
"""

import hashlib
import http.client
import re
import urllib.request
from collections.abc import Iterator
from pathlib import Path

BASE = "https://data.binance.vision/data"

PAIRS = ["ETHUSDT", "SOLUSDT", "LTCUSDT"]
BENCHMARK_DAYS = [
    "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01",
]
DAYS = [
    "2023-03-24",  # spot halted for about two and a half hours
    "2024-12-31", "2025-01-01",  # either side of millisecond to microsecond times
    "2025-10-10",  # extreme prints that Binance called a display issue
    *BENCHMARK_DAYS,
]


def paths(pairs=PAIRS, days=DAYS) -> Iterator[str]:
    """The path of every .zip, relative to BASE."""
    for pair in pairs:
        for day in days:
            yield f"spot/daily/trades/{pair}/{pair}-trades-{day}.zip"
            yield f"spot/daily/aggTrades/{pair}/{pair}-aggTrades-{day}.zip"
            yield f"spot/daily/klines/{pair}/1m/{pair}-1m-{day}.zip"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "tickaudit"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        return reply.read()


def _write(path: Path, content: bytes) -> None:
    """Through a temporary name, so a stopped run leaves no half file under the real one."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(content)
    part.replace(path)


def _digest(checksum: bytes) -> str | None:
    """The SHA-256 a checksum file holds, or None if it holds none."""
    words = checksum.split()
    if words and re.fullmatch(rb"[0-9a-fA-F]{64}", words[0]):
        return words[0].decode().lower()
    return None


def _holds(path: Path, digest: str | None) -> bool:
    return (
        digest is not None
        and path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    )


def _fetch(path: str, root: Path, base: str) -> str:
    """One .zip with its checksum: 'kept' or 'fetched', or an error if not verified."""
    target = root / path
    checksum = target.with_name(target.name + ".CHECKSUM")
    if checksum.is_file() and _holds(target, _digest(checksum.read_bytes())):
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Asked for again: the local checksum may be what is damaged.
    published = _get(f"{base}/{path}.CHECKSUM")
    want = _digest(published)
    if want is None:
        raise ValueError("the published checksum file holds no SHA-256")
    _write(checksum, published)
    if _holds(target, want):
        return "kept"
    content = _get(f"{base}/{path}")
    if hashlib.sha256(content).hexdigest() != want:
        raise ValueError("SHA-256 does not match the published checksum")
    _write(target, content)
    return "fetched"


def fetch_all(root: Path, base: str = BASE) -> list[str]:
    """Download every benchmark file under `root`; return the paths that failed."""
    failed = []
    todo = list(paths())
    for number, path in enumerate(todo, 1):
        try:
            said = _fetch(path, Path(root), base)
        except (OSError, ValueError, http.client.HTTPException) as error:
            failed.append(path)
            said = f"FAILED: {error}"
        print(f"{number}/{len(todo)} {path.rsplit('/', 1)[-1]} {said}", flush=True)
    return failed
