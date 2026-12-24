"""The commands.

Exit status 0: the work was done, whatever the rules found. 1: a pair-day could not be
read or audited or has no trades file, a report could not be written, learning or the
benchmark failed, or a download failed. 2: wrong use, no trades file at all, --learn was
refused, or `score` lacks a benchmark file or a learning library; `serve` without the
`mcp` package, with no pair-day in --data or with a --reports that cannot be written.
130: stopped by Ctrl-C.
"""

import argparse
import asyncio
import contextlib
import multiprocessing
import os
import signal
import sys
import tempfile
from pathlib import Path

from tickaudit import audit, fetch, report
from tickaudit.days import (
    UnreadableFile,
    _inside,
    _linked_folders,
    find_days,
    without_trades,
)


# Of `audit`, for its help and the README.
EXIT_STATUS = (
    "The exit status is 0 when the audit was done, even where rules failed; 1 when a "
    "pair-day could not be audited or has no trades file, or when learning or writing "
    "the report failed; 2 for wrong use, which includes a folder that cannot be listed "
    "or has no trades file at all, and too few days to learn from."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tickaudit", description="Audits files of exchange trades."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "audit", help="check every pair-day in a folder", epilog=EXIT_STATUS
    )
    run.add_argument("dir", type=Path, help="a folder in Binance's own layout")
    run.add_argument("--out", type=Path, default=Path("reports"), help="where to write")
    run.add_argument(
        "--learn", action="store_true", help="add the learned detector's leads"
    )
    score = commands.add_parser("score", help="run the benchmark of planted faults")
    score.add_argument("dir", type=Path, help="the folder `fetch` downloaded into")
    score.add_argument("--out", type=Path, default=Path("reports"), help="where to write")
    score.add_argument("--seed", type=int, default=0, help="where the faults go")
    serve = commands.add_parser("serve", help="serve audits to AI agents (needs mcp)")
    serve.add_argument("--data", type=Path, required=True, help="the folder to audit")
    serve.add_argument("--reports", type=Path, required=True, help="where to write")
    get = commands.add_parser("fetch", help="download the benchmark days")
    get.add_argument("--root", type=Path, default=Path("data/binance-vision"))
    return parser


def _wrong(message: str) -> int:
    print(f"tickaudit: {message}", file=sys.stderr)
    return 2


def _unwritable(out: Path, names) -> str | None:
    """Why the report could not be written into `out`, which is made if need be."""
    try:
        if out.exists() and not out.is_dir():
            return "it is not a folder"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out) as probe:
            probe.write(b"x")
        for name in names:
            if (out / name).is_dir() and not (out / name).is_symlink():
                return f"{name} in it is a folder"
    except OSError as error:
        return error.strerror
    return None


def _learn(root: Path, audits: list) -> tuple:
    """(leads, day scores, why not for the summary, why not for the terminal, status).

    The summary may be passed on, so an unforeseen failure is only named there: its
    text, which may hold anything, goes to the terminal.
    """
    if why := audit.cannot_learn(audits):
        return None, None, why, why, 2
    count = sum(a.error is None for a in audits)
    print(
        f"Learning from {count} pair-days; this takes minutes on a large folder",
        flush=True,
    )
    try:
        return *audit.learn(root, audits), None, None, 0
    except audit.Refused as error:
        return None, None, str(error), str(error), 2
    except UnreadableFile as error:
        why = f"{error.path.name}: {error.reason}"
        return None, None, why, why, 1
    except Exception as error:
        kind = type(error).__name__
        # An OSError's own text holds the whole path; its strerror does not.
        text = " ".join(str(getattr(error, "strerror", None) or error).split())
        return None, None, kind, f"{kind}: {text}" if text else kind, 1


def _refused_out(root: Path, out: Path, names, option: str = "--out") -> int:
    """2, with the reason said, where the files `names` must not or cannot go in `out`.
    0 where they can, and `out` is then there.
    """
    try:
        inside = any(_inside(out, folder) for folder in [root, *_linked_folders(root)])
    except OSError as error:
        return _wrong(f"{option} {out} cannot be used: {error.strerror}")
    if inside:
        return _wrong(f"{option} {out} is inside the data folder {root}")
    if why := _unwritable(out, names):
        return _wrong(f"{option} {out} cannot be written: {why}")
    return 0


def _no_days(root: Path) -> int:
    """2, with the reason said, where `root` holds no trades file or its pair-days
    cannot all be named. 0 otherwise.
    """
    try:
        if not find_days(root):
            return _wrong(
                f"no pair-days with a trades file in {root}: "
                "expected spot/daily/trades/PAIR/PAIR-trades-DAY.zip"
            )
        without_trades(root)
    except UnreadableFile as error:
        # Refused: the days that would be left out cannot be named.
        return _wrong(f"{error.path}: {error.reason}")
    return 0


def _audit(root: Path, out: Path, learn: bool) -> int:
    if status := _no_days(root) or _refused_out(root, out, report.FILES):
        return status
    lost = without_trades(root)
    audits = audit.audit_folder(root)
    leads, status = None, 0
    try:
        if not learn:
            report.write(audits, out, lost=lost)
        else:
            # The rules' files first: learning takes long, and may be killed.
            why = "it had not finished when this was written"
            report.write(audits, out, unlearned=why, lost=lost)
            leads, scores, why, said, status = _learn(root, audits)
            report.write(audits, out, leads, scores, why, lost)
            if said:
                print(f"tickaudit: the learned part did not finish: {said}", file=sys.stderr)
    except OSError as error:
        print(
            f"tickaudit: the report in {out} could not be written and is not "
            f"complete: {error.strerror}",
            file=sys.stderr,
        )
        return 1

    def having(status: str) -> int:
        return sum(any(r.status == status for r in a.results) for a in audits)

    broken = sum(a.error is not None for a in audits)
    days = f"{len(audits)} pair-day{'' if len(audits) == 1 else 's'}"
    print(f"{days}, {having('fail')} with failures")
    also = []
    if listed := having("listed"):
        also.append(f"{listed} with something listed")
    if unchecked := having("missing"):
        also.append(f"{unchecked} with rules that could not be checked")
    if also:
        print(f"{', '.join(also)}: see the summary")
    if broken:
        print(f"{broken} could not be read or audited")
    if lost:
        have, were = ("has", "was") if len(lost) == 1 else ("have", "were")
        print(
            f"{len(lost)} more {have} no trades file and {were} not audited: "
            f"{report.names(lost)}"
        )
    if leads is not None:
        print(f"Leads (trades worth a look): {len(leads):,}, in {out / 'leads.csv'}")
    print(f"Report: {out / 'summary.md'}")
    return status or (1 if broken or lost else 0)


def _score(root: Path, out: Path, seed: int) -> int:
    # Here and not at the top: only this command needs it.
    from tickaudit import benchmark

    if seed < 0:
        return _wrong("--seed must be zero or more")
    try:
        absent = benchmark.absent(root)
    except UnreadableFile as error:
        return _wrong(f"{error.path}: {error.reason}")
    if absent:
        _wrong(f"{len(absent)} benchmark files are not in {root}:")
        for name in absent:
            print(f"  {name}", file=sys.stderr)
        print(f"Download them with: tickaudit fetch --root {root}", file=sys.stderr)
        return 2
    if status := _refused_out(root, out, benchmark.FILES):
        return status
    try:
        benchmark.run(root, out, seed)
    except audit.Refused as error:
        return _wrong(str(error))
    except Exception as error:
        kind = type(error).__name__
        # An OSError's own text holds the whole path; its strerror does not.
        text = " ".join(str(getattr(error, "strerror", None) or error).split())
        print(f"tickaudit: the benchmark did not finish: {kind}: {text}", file=sys.stderr)
        return 1
    print(f"Table: {out / benchmark.FILES[0]}")
    return 0


def _serve(data: Path, reports: Path) -> int:
    # Here and not at the top: only this command needs `mcp`, which is optional.
    try:
        from tickaudit import server
    except ImportError as error:
        if (error.name or "").split(".")[0] not in ("mcp", "mcp_types"):
            raise
        return _wrong('serve needs the mcp package: pip install "mcp>=2,<3"')
    if status := _no_days(data) or _refused_out(data, reports, report.FILES, "--reports"):
        return status
    asyncio.run(_until_stopped(server.build(data, reports)))
    return 0


async def _until_stopped(app) -> None:
    # Watched by the event loop, which wakes for Ctrl-C whichever thread the system
    # hands it to. Windows has no such handler and keeps Python's own.
    with contextlib.suppress(NotImplementedError):
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, _stop_serving)
    await app.run_stdio_async()


def _stop_serving(*_) -> None:
    """Ctrl-C while serving. The thread that reads standard input cannot be interrupted,
    so the process leaves at once; a report it was writing stays without an id.
    """
    for worker in multiprocessing.active_children():
        worker.terminate()
    os.write(2, b"tickaudit: stopped\n")
    os._exit(130)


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
            return _audit(args.dir, args.out, args.learn)
        if args.command == "score":
            return _score(args.dir, args.out, args.seed)
        if args.command == "serve":
            return _serve(args.data, args.reports)
        return _fetch(args.root)
    except KeyboardInterrupt:
        print("tickaudit: stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
