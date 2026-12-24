"""The commands.

Exit status 0: the work was done, whatever the rules found. 1: a pair-day could not be
read or audited, a report could not be written, or a download failed. 2: wrong use.
130: stopped by Ctrl-C.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from tickaudit import audit, fetch, report
from tickaudit.days import UnreadableFile, find_days


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tickaudit", description="Audits files of exchange trades."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("audit", help="check every pair-day in a folder")
    run.add_argument("dir", type=Path, help="a folder in Binance's own layout")
    run.add_argument("--out", type=Path, default=Path("reports"), help="where to write")
    get = commands.add_parser("fetch", help="download the benchmark days")
    get.add_argument("--root", type=Path, default=Path("data/binance-vision"))
    return parser


def _wrong(message: str) -> int:
    print(f"tickaudit: {message}", file=sys.stderr)
    return 2


def _inside(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or under it, with links resolved."""
    path = path.resolve()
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


def _unwritable(out: Path) -> str | None:
    """Why the report could not be written into `out`, which is made if need be."""
    try:
        if out.exists() and not out.is_dir():
            return "it is not a folder"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out) as probe:
            probe.write(b"x")
        for name in report.FILES:
            if (out / name).is_dir() and not (out / name).is_symlink():
                return f"{name} in it is a folder"
    except OSError as error:
        return error.strerror
    return None


def _audit(root: Path, out: Path) -> int:
    try:
        if not find_days(root):
            return _wrong(
                f"no pair-days in {root}: "
                "expected spot/daily/trades/PAIR/PAIR-trades-DAY.zip"
            )
    except UnreadableFile as error:
        # Refused here: the days that would be left out cannot be named.
        return _wrong(f"{error.path}: {error.reason}")
    try:
        inside = any(_inside(out, folder) for folder in [root, *_linked_folders(root)])
    except OSError as error:
        return _wrong(f"--out {out} cannot be used: {error.strerror}")
    if inside:
        return _wrong(f"--out {out} is inside the data folder {root}")
    if why := _unwritable(out):
        return _wrong(f"--out {out} cannot be written: {why}")
    audits = audit.audit_folder(root)
    try:
        report.write(audits, out)
    except OSError as error:
        print(
            f"tickaudit: the report in {out} could not be written and is not "
            f"complete: {error.strerror}",
            file=sys.stderr,
        )
        return 1
    failing = sum(any(r.status == "fail" for r in a.results) for a in audits)
    broken = sum(a.error is not None for a in audits)
    print(f"{len(audits)} pair-day{'' if len(audits) == 1 else 's'}, {failing} with failures")
    if broken:
        print(f"{broken} could not be read or audited")
    print(f"Report: {out / 'summary.md'}")
    return 1 if broken else 0


def _fetch(root: Path) -> int:
    failed = fetch.fetch_all(root)
    if not failed:
        print(f"Every file is verified under {root}")
        return 0
    files = "file" if len(failed) == 1 else "files"
    print(f"{len(failed)} {files} could not be downloaded or verified:")
    for path in failed:
        print(f"  {path}")
    return 1


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as stop:  # argparse has said what was wrong, or shown help
        return stop.code
    try:
        if args.command == "audit":
            return _audit(args.dir, args.out)
        return _fetch(args.root)
    except KeyboardInterrupt:
        print("tickaudit: stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
