"""Writing an audit as three tables and a summary in plain English."""

import csv
import re
from pathlib import Path

from tickaudit.audit import DayAudit
from tickaudit.crossfile import CROSS
from tickaudit.rules import SINGLE

RULES = [*SINGLE, *CROSS]
# Every file this kit puts in an output folder, the later ones included.
FILES = ["ledger.csv", "rules.csv", "flags.csv", "summary.md", "leads.csv", "days.csv"]

# The summary stays readable however much is wrong: the tables hold the rest.
_MAX_DAYS = 60  # lines of the table of pair-days
_MAX_ENTRIES = 30  # entries of any one list
_MAX_EXAMPLES = 3  # spans shown for one failed rule on one pair-day
_MAX_TEXT = 300  # characters of a detail or reason
_MAX_NOTE = 500  # characters of a note; room for the longest candle_minutes note

# The grid note says only this when nothing was left unchecked.
_GRID_IN_FULL = re.compile(r"Inferred steps: price [\d.]+, quantity [\d.]+\.")


def write(audits: list[DayAudit], out: Path, leads=None, day_scores=None) -> None:
    """Write ledger.csv, rules.csv, flags.csv and summary.md into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # One from an earlier run would be read as this run's.
    if leads is None:
        (out / "leads.csv").unlink(missing_ok=True)
    if day_scores is None:
        (out / "days.csv").unlink(missing_ok=True)
    _write_ledger(audits, out)
    _write_rules(audits, out)
    _write_flags(audits, out)
    with _open(out / "summary.md") as handle:
        handle.write("\n".join(_summary(audits)) + "\n")


def _open(path: Path):
    # A link left under one of our names is replaced, never written through.
    path.unlink(missing_ok=True)
    return open(path, "w", encoding="utf-8", newline="")


def _status(audit: DayAudit) -> dict[str, str]:
    return {result.rule: result.status for result in audit.results}


def _flagged(audit: DayAudit) -> int:
    return int(audit.flagged.sum())


def _write_ledger(audits: list[DayAudit], out: Path) -> None:
    with _open(out / "ledger.csv") as handle:
        table = csv.writer(handle, lineterminator="\n")
        table.writerow(
            ["pair", "day", "rows_read", "rows_flagged", "rows_clean", *RULES, "error"]
        )
        for audit in audits:
            if audit.error is not None:
                empty = [""] * (3 + len(RULES))
                table.writerow([audit.pair, audit.day, *empty, audit.error])
                continue
            status = _status(audit)
            flagged = _flagged(audit)
            # Empty for a rule that was not checked: a zero would read as a pass.
            by_rule = [
                audit.covered[rule]
                if status.get(rule) == "fail"
                else ("" if status.get(rule, "missing") == "missing" else 0)
                for rule in RULES
            ]
            table.writerow(
                [audit.pair, audit.day, audit.rows, flagged, audit.rows - flagged]
                + by_rule
                + [""]
            )


def _write_rules(audits: list[DayAudit], out: Path) -> None:
    with _open(out / "rules.csv") as handle:
        table = csv.writer(handle, lineterminator="\n")
        table.writerow(
            ["pair", "day", "rule", "status", "spans", "rows_covered",
             "spans_written", "note"]
        )
        for audit in audits:
            if audit.error is not None:
                for rule in RULES:
                    note = f"Not audited: {audit.error}"
                    table.writerow(
                        [audit.pair, audit.day, rule, "missing", "", "", "", note]
                    )
                continue
            for result in audit.results:
                missing = result.status == "missing"
                counts = (
                    ["", "", ""]
                    if missing
                    else [
                        audit.spans[result.rule],
                        audit.covered[result.rule],
                        len(result.spans),
                    ]
                )
                table.writerow(
                    [audit.pair, audit.day, result.rule, result.status, *counts,
                     result.note]
                )


def _write_flags(audits: list[DayAudit], out: Path) -> None:
    columns = ["pair", "day", "rule", "status", "first_row", "last_row", "detail"]
    with _open(out / "flags.csv") as handle:
        csv.writer(handle, lineterminator="\n").writerow(columns)
        for audit in audits:
            for result in audit.results:
                if result.status in ("fail", "listed"):
                    spans = result.spans.assign(
                        pair=audit.pair, day=audit.day,
                        rule=result.rule, status=result.status,
                    )
                    spans[columns].to_csv(
                        handle, header=False, index=False, lineterminator="\n"
                    )


def _short(text: str, limit: int = _MAX_TEXT) -> str:
    """On one line, and cut at a word if it is longer than `limit`."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit + 1].rpartition(" ")[0]
    return f"{cut or text[:limit]} ..."


def _note(rule: str, note: str) -> str:
    # The end of the grid note matters, and its sentences are few.
    if rule == "grid":
        return " ".join(note.split())
    short = _short(note, _MAX_NOTE)
    if short != " ".join(note.split()):
        short += " (rules.csv has the full note)"
    return short


def _none(read: int) -> str:
    """What an empty list means: nothing found in what was audited."""
    if not read:
        return "No pair-day was audited."
    return f"None in the {_count(read, 'pair-day')} audited."


def _count(number: int, thing: str) -> str:
    return f"{number:,} {thing}{'' if number == 1 else 's'}"


def _capped(entries: list[list[str]], where: str, none: str = "None.") -> list[str]:
    """The lines of the first entries, and how many were left out."""
    if not entries:
        return [none]
    lines = [line for entry in entries[:_MAX_ENTRIES] for line in entry]
    if (left := len(entries) - _MAX_ENTRIES) > 0:
        lines.append(f"- {left:,} more left out here; {where} has them all.")
    return lines


def _in_part(audit: DayAudit) -> list[tuple[str, str]]:
    """(rule, note) for a rule that gave a verdict but could not check everything."""
    found = []
    for result in audit.results:
        if result.status == "missing" or not result.note:
            continue
        if result.rule == "quote_amount" or (
            result.rule == "grid" and not _GRID_IN_FULL.fullmatch(result.note)
        ):
            found.append((result.rule, result.note))
    return found


def _verdict(audit: DayAudit) -> str:
    if audit.error is not None:
        what = "unreadable file" if audit.unreadable else "error"
        return f"not audited: {what}"
    status = _status(audit)
    failed = [rule for rule, s in status.items() if s == "fail"]
    listed = [rule for rule, s in status.items() if s == "listed"]
    unchecked = [rule for rule, s in status.items() if s == "missing"]
    part = [rule for rule, _ in _in_part(audit)]
    checked = len(status) - len(unchecked)
    if failed:
        said = [f"FAILED: {', '.join(failed)}"]
    elif not listed and not unchecked and not part:
        return f"all {len(status)} rules passed"
    else:
        said = [f"no failure in the {checked} rules checked"]
    if listed:
        said.append(f"listed: {', '.join(listed)}")
    if part:
        said.append(f"checked only in part: {', '.join(part)}")
    if unchecked:
        said.append(f"not checked: {', '.join(unchecked)}")
    return "; ".join(said)


def _table(audits: list[DayAudit]) -> list[str]:
    shown = audits
    if len(audits) > _MAX_DAYS:
        # Those with something wrong come before the rest.
        order = sorted(
            range(len(audits)),
            key=lambda i: not (
                audits[i].error is not None or "fail" in _status(audits[i]).values()
            ),
        )
        shown = [audits[i] for i in sorted(order[:_MAX_DAYS])]
    lines = ["| Pair | Day | Trades | Result |", "| --- | --- | ---: | --- |"]
    for audit in shown:
        rows = "" if audit.error is not None else f"{audit.rows:,}"
        lines.append(f"| {audit.pair} | {audit.day} | {rows} | {_verdict(audit)} |")
    if left := len(audits) - len(shown):
        lines += ["", f"{left:,} pair-days left out of this table; ledger.csv has them all."]
    return lines


def _failures(audits: list[DayAudit]) -> list[list[str]]:
    entries = []
    for audit in audits:
        for result in audit.results:
            if result.status != "fail":
                continue
            total = audit.spans[result.rule]
            said = (
                f"- {audit.pair} {audit.day}, {result.rule}: {_count(total, 'span')} "
                f"covering {_count(audit.covered[result.rule], 'row')}."
            )
            if total > len(result.spans):
                said += (
                    f" The list is cut: flags.csv holds only the first "
                    f"{len(result.spans):,} of the {total:,} spans."
                )
            entry = [said]
            examples = result.spans.head(_MAX_EXAMPLES)
            for first, last, detail in zip(
                examples["first_row"], examples["last_row"], examples["detail"]
            ):
                where = f"row {first}" if first == last else f"rows {first} to {last}"
                entry.append(f"  - {where}: {_short(detail)}")
            if total > len(examples):
                more = f"  - and {_count(total - len(examples), 'more span')}"
                if total > len(result.spans):
                    more += f"; flags.csv has the first {len(result.spans):,}"
                else:
                    more += " in flags.csv"
                entry.append(more)
            entries.append(entry)
    return entries


def _listings(audits: list[DayAudit], none: str) -> list[str]:
    lines = []
    for rule in RULES:
        found = [
            (audit, result)
            for audit in audits
            for result in audit.results
            if result.rule == rule and result.status == "listed"
        ]
        if not found:
            continue
        notes = {result.note for _, result in found}
        entries = []
        for audit, result in found:
            total = audit.spans[rule]
            said = (
                f"- {audit.pair} {audit.day}: {_count(total, 'span')} covering "
                f"{_count(audit.covered[rule], 'row')}. First: "
                f"{_short(result.spans['detail'].iloc[0])}"
            )
            if total > len(result.spans):
                said += (
                    f" The list is cut: flags.csv holds only the first "
                    f"{len(result.spans):,} of the {total:,} spans."
                )
            entry = [said]
            if len(notes) > 1 and result.note:
                entry.append(f"  - {_note(rule, result.note)}")
            entries.append(entry)
        lines += [f"### {rule}", ""]
        if len(notes) == 1 and (note := notes.pop()):
            note = " ".join(note.split())
            if len(found) > 1:  # or its numbers would read as a total
                note = f"The same for each of these pair-days: {note}"
            lines += [note, ""]
        lines += _capped(entries, "flags.csv") + [""]
    return lines[:-1] if lines else [none]


def _unchecked(audits: list[DayAudit]) -> list[list[str]]:
    """One entry for each rule and reason, with the pair-days it applies to."""
    found: dict[tuple[str, str, str], list[str]] = {}
    for audit in audits:
        name = f"{audit.pair} {audit.day}"
        for result in audit.results:
            if result.status == "missing":
                key = ("not checked", result.rule, result.note)
                found.setdefault(key, []).append(name)
        for rule, note in _in_part(audit):
            found.setdefault(("checked only in part", rule, note), []).append(name)
    entries = []
    for (how, rule, note), names in sorted(
        found.items(), key=lambda item: (RULES.index(item[0][1]), item[0][0])
    ):
        which = ", ".join(names[:3])
        if len(names) > 3:
            which += f" and {len(names) - 3:,} more"
        said = _note(rule, note)
        if len(names) > 1:
            said = f"The same for each of these pair-days: {said}"
        entries.append([f"- {rule}, {how} on {which}. {said}"])
    return entries


def _summary(audits: list[DayAudit]) -> list[str]:
    read = [audit for audit in audits if audit.error is None]
    pairs = sorted({audit.pair for audit in audits})
    days = sorted({audit.day for audit in audits})
    named = ", ".join(pairs[:10]) + (f" and {len(pairs) - 10:,} more" if pairs[10:] else "")
    span = days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}" if days else "none"
    lines = [
        "# Trade file audit",
        "",
        f"Found: {_count(len(audits), 'pair-day')} (pairs: {named or 'none'}; "
        f"{_count(len(days), 'day')}: {span}).",
        "",
        f"Audited: {f'{len(read):,} of them' if read else 'none of them'}, "
        f"{_count(sum(audit.rows for audit in read), 'trade')} read.",
        "",
        f"Each pair-day is checked against {len(RULES)} exact rules. A rule **fails** "
        "when the files break it, **lists** what is worth knowing but is not a fault, "
        "and is **not checked** when what it needs is absent or cannot be determined, "
        "which is not a pass. Rows count from 0 in the trades file. For a gap, such as "
        "a silence or a stretch of minutes without trades, the rows named and counted "
        "are the trades on either side of it.",
    ]
    if left := len(audits) - len(read):
        lines += [
            "",
            f"{_count(left, 'pair-day')} {'was' if left == 1 else 'were'} not audited "
            "(see the end). No rule was checked there, and nothing below covers "
            f"{'it' if left == 1 else 'them'}.",
        ]
    alone = [
        f"{audit.pair} {audit.day}"
        for audit in read
        if all(_status(audit).get(rule) == "missing" for rule in CROSS)
    ]
    if alone:
        which = ", ".join(alone[:3]) + (
            f" and {len(alone) - 3:,} more" if alone[3:] else ""
        )
        lines += [
            "",
            f"Only the trades file was there for {_count(len(alone), 'pair-day')} "
            f"({which}). For these the rules cannot tell whether the file was cut short.",
        ]
    lines += ["", "## Result", ""] + _table(audits)
    none = _none(len(read))
    lines += ["", "## Failures", ""] + _capped(_failures(audits), "rules.csv", none)
    lines += ["", "## Listed (worth knowing, not faults)", ""] + _listings(audits, none)
    unchecked = _unchecked(audits)
    if left:
        unchecked.insert(
            0, [f"- every rule, on the {_count(left, 'pair-day')} not audited."]
        )
    lines += ["", "## Could not be checked", ""] + _capped(unchecked, "rules.csv")
    broken = [
        [f"- {audit.pair} {audit.day}: {_short(audit.error)}"]
        for audit in audits
        if audit.unreadable
    ]
    lines += ["", "## Unreadable files", ""] + _capped(broken, "ledger.csv")
    crashed = [
        [f"- {audit.pair} {audit.day}: {_short(audit.error)}"]
        for audit in audits
        if audit.error is not None and not audit.unreadable
    ]
    if crashed:
        lines += ["", "## Days that could not be audited", ""]
        lines += _capped(crashed, "ledger.csv")
    return lines
