"""Writing an audit as tables and a summary in plain English."""

import csv
import re
from pathlib import Path

from tickaudit.audit import DayAudit
from tickaudit.crossfile import CROSS
from tickaudit.rules import SINGLE

RULES = [*SINGLE, *CROSS]
# What each rule checks, in one line.
MEANINGS = {
    "trade_ids": "each trade id is one more than the id on the row before.",
    "time_order": "no trade's time is earlier than the time on the row before.",
    "time_in_day": "every time falls inside the UTC day in the file's name, in the unit "
    "(milliseconds or microseconds) that most of the file uses.",
    "positive": "every price, quantity and quote amount is above zero.",
    "quote_amount": "each quote amount is price times quantity; a difference under "
    "0.00000001 does not fail and is told in a note.",
    "grid": "every price and quantity is a whole number of steps; the steps are found "
    "in the day's own values, not taken from the exchange.",
    "silence": "lists stretches of more than five minutes without a trade, also at the "
    "start and end of the day; it never fails.",
    "agg_ids": "the aggregated trades cover every trade id exactly once, none of the "
    "ids they claim is missing from the trades file, and no trade id is repeated.",
    "agg_values": "each aggregated trade's price, side, time and summed quantity match "
    "its trades; a difference does not say which of the two files is wrong.",
    "candle_values": "each one-minute candle's prices, volumes and number of trades "
    "match the trades of its minute; a single wrong trade can fail its whole minute, so "
    "not every row named is wrong; in a minute without trades the volumes and the number "
    "must be zero and the prices are not checked; a difference does not say which of the "
    "two files is wrong.",
    "candle_minutes": "every minute with trades has a candle, no minute has two and "
    "no candle lies outside the day. Where none of this fails, minutes without trades "
    "are listed, except one whose candle still reports trades or volume: "
    "candle_values fails that.",
}
# What can be wrong with every rule passed, also where all three files are there.
UNCHECKED = (
    "the numbers of the aggregated trades, the best-match columns, the candles' closing "
    "times and last column, the order of rows in those two files, or a candle's opening "
    "time moved within its own minute"
)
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


def write(
    audits: list[DayAudit], out: Path, leads=None, day_scores=None, unlearned=None,
    lost=(),
) -> None:
    """Write ledger.csv, rules.csv, flags.csv and summary.md into `out`, and leads.csv
    and days.csv where `leads` and `day_scores` are given.

    `unlearned` says why learning was asked for and there are no leads. `lost` holds
    the (pair, day) that have other files and no trades file, from `without_trades`.
    """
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
    learned = []
    if unlearned is not None:
        learned += ["", "## Leads from the learned detector", ""]
        learned.append(
            "The learned part did not finish, so there are no leads and no day check. "
            f"Reason: {_short(unlearned)}."
        )
    if leads is not None:
        with _open(out / "leads.csv") as handle:
            leads.to_csv(handle, index=False, lineterminator="\n")
        learned += _leads(audits, leads)
    if day_scores is not None:
        with _open(out / "days.csv") as handle:
            day_scores.to_csv(handle, index=False, lineterminator="\n")
        learned += _day_check(day_scores)
    with _open(out / "summary.md") as handle:
        handle.write("\n".join(_summary(audits, learned, lost)) + "\n")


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


def names(pair_days: list[tuple[str, str]]) -> str:
    """The first of these pair-days by name, and how many more there are."""
    said = ", ".join(f"{pair} {day}" for pair, day in pair_days[:_MAX_ENTRIES])
    left = len(pair_days) - _MAX_ENTRIES
    return said + (f" and {left:,} more" if left > 0 else "")


def _capped(entries: list[list[str]], where: str, none: str = "None.") -> list[str]:
    """The lines of the first entries, and how many were left out."""
    if not entries:
        return [none]
    lines = [line for entry in entries[:_MAX_ENTRIES] for line in entry]
    if (left := len(entries) - _MAX_ENTRIES) > 0:
        lines.append(f"- {left:,} more left out here; {where} has them all.")
    return lines


def in_part(rule: str, status: str, note: str) -> bool:
    """Whether a rule with this verdict could not check everything."""
    if status == "missing" or not note:
        return False
    return rule == "quote_amount" or (
        rule == "grid" and not _GRID_IN_FULL.fullmatch(note)
    )


def _in_part(audit: DayAudit) -> list[tuple[str, str]]:
    """(rule, note) for a rule that gave a verdict but could not check everything."""
    return [
        (result.rule, result.note)
        for result in audit.results
        if in_part(result.rule, result.status, result.note)
    ]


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


def _doubt(audit: DayAudit) -> int:
    """0 for a pair-day that failed or was not audited, 1 for one with something listed
    or not checked in full, 2 for one that passed.
    """
    said = _status(audit).values()
    if audit.error is not None or "fail" in said:
        return 0
    return 1 if "listed" in said or "missing" in said or _in_part(audit) else 2


def _table(audits: list[DayAudit]) -> list[str]:
    shown = audits
    if len(audits) > _MAX_DAYS:
        order = sorted(range(len(audits)), key=lambda i: _doubt(audits[i]))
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


def _leads(audits: list[DayAudit], leads) -> list[str]:
    flagged = {(a.pair, a.day): a.flagged for a in audits if a.error is None}
    overlap = any(
        flagged[pair, day][row]
        for pair, day, row in zip(leads["pair"], leads["day"], leads["row"])
    )
    lines = [
        "",
        "## Leads from the learned detector",
        "",
        "A lead is a trade that looks unlike the others and is worth a look. It is not "
        "proven to be wrong. Each pair-day is scored by models trained on other days, "
        "and its highest-scoring rows become leads: at most one for every 10,000 rows "
        "that can be one, none where there are fewer than 10,000, and fewer where "
        "scores tie. Leads come from sound files as from damaged ones, so their number "
        "says nothing about the quality of a file.",
    ]
    if left := sum(audit.error is not None for audit in audits):
        were = "was not audited and took" if left == 1 else "were not audited and took"
        lines += ["", f"{_count(left, 'pair-day')} {were} no part."]
    if not len(leads):
        return lines + ["", "No leads."]
    # The highest of each pair-day: scores of different pair-days do not compare.
    shown = (
        leads.sort_values("score", ascending=False, kind="stable")
        .drop_duplicates(["pair", "day"])
        .sort_values(["pair", "day"])
    )
    cut = f", for the first {_MAX_ENTRIES} of them" if len(shown) > _MAX_ENTRIES else ""
    lines += [
        "",
        "Some of them are rows that a rule flagged (flags.csv)."
        if overlap
        else "Rows that a failed rule flagged are left out of the leads.",
        "",
        f"{_count(len(leads), 'lead')}; leads.csv has "
        f"{'it' if len(leads) == 1 else 'them all'}. Shown here: the highest-scoring one "
        f"of each pair-day that has any{cut}. A score is the row's rank among the rows of its "
        "own pair-day, from 0 to 1. Under each are the features that raised its score "
        "most, with their values: what the detector went by, not what happened. A "
        "window is the trade with eight on either side; prices are counted in price "
        "steps, and logs are natural, of microseconds for times. Along its side (or the "
        "next side) means counted upwards for a purchase by the taker and downwards for "
        "a sale.",
        "",
    ]
    for lead in shown.head(_MAX_ENTRIES).itertuples():
        lines.append(
            f"- {lead.pair} {lead.day}, row {lead.row}, trade id {lead.id}, "
            f"score {lead.score:.8f}"
        )
        lines.append(f"  - {lead.reasons or 'no feature raised the score'}")
    if (left := len(shown) - _MAX_ENTRIES) > 0:
        lines.append(
            f"- {_count(left, 'more pair-day')} with leads left out here; "
            "leads.csv has them all."
        )
    return lines


def _day_check(scores) -> list[str]:
    where = "here" if len(scores) <= _MAX_DAYS else "in days.csv"
    lines = [
        "",
        "## Day check",
        "",
        "For each pair, a small classifier tries to tell the minutes of one day from "
        "the minutes of the pair's other days in this folder, by their trade count, "
        "sizes, share bought, price range and repeated times. A score near 1 means "
        "that the day is easy to tell apart; about 0.5 or below, that it is not. A "
        "high score says that the day differs, not that anything is wrong with it: "
        "markets differ between days too, so every day is shown side by side "
        f"{where}, with the features the classifier used most.",
    ]
    per_pair = scores.groupby("pair")["auc"].agg(["size", "count"])
    if ((per_pair["size"] == 2) & (per_pair["count"] > 0)).any():
        lines += [
            "",
            "Where a pair has only two days here, a score is one day compared with the "
            "other, and cannot say which of the two is the unusual one.",
        ]
    why = scores.attrs.get("why", {})
    shown = scores
    if len(scores) > _MAX_DAYS:
        order = scores["auc"].sort_values(ascending=False, kind="stable").index
        shown = scores.loc[order[:_MAX_DAYS].sort_values()]
    lines += ["", "| Pair | Day | Score | Features used most |"]
    lines += ["| --- | --- | --- | --- |"]
    for row in shown.itertuples():
        score = f"{row.auc:.3f}"
        if (row.pair, row.day) in why:
            score = f"no score: {why[row.pair, row.day]}"
        lines.append(f"| {row.pair} | {row.day} | {score} | {row.top_features} |")
    if left := len(scores) - len(shown):
        lines += ["", f"{left:,} pair-days left out of this table; days.csv has them all."]
    return lines


def _summary(audits: list[DayAudit], learned: list[str], lost) -> list[str]:
    read = [audit for audit in audits if audit.error is None]
    pairs = sorted({audit.pair for audit in audits})
    days = sorted({audit.day for audit in audits})
    named = ", ".join(pairs[:10]) + (f" and {len(pairs) - 10:,} more" if pairs[10:] else "")
    if len(days) > 1:
        span = f" between {days[0]} and {days[-1]}"
    else:
        span = f": {days[0] if days else 'none'}"
    lines = [
        "# Trade file audit",
        "",
        f"Found: {_count(len(audits), 'pair-day')} (pairs: {named or 'none'}; "
        f"{_count(len(days), 'day')}{span}).",
        "",
    ]
    if lost:
        have, were, it = (
            ("has", "It was", "it") if len(lost) == 1 else ("have", "They were", "them")
        )
        lines += [
            f"No trades file was found for {_count(len(lost), 'more pair-day')}, which "
            f"{have} aggregated trades or candles: {names(lost)}. {were} not audited, "
            f"and nothing below covers {it}.",
            "",
        ]
    lines += [
        f"Audited: {f'{len(read):,} of them' if read else 'none of them'}, "
        f"{_count(sum(audit.rows for audit in read), 'trade')} read.",
        "",
        f"Each pair-day is checked against {len(RULES)} exact rules. A rule **fails** "
        "when the files break it, **lists** what is worth knowing but is not a fault, "
        "and is **not checked** when what it needs is absent or cannot be determined, "
        "which is not a pass. A pass means that the rule found nothing, not that the "
        "file is right. Rows count from 0 in the trades file. For a gap, such as "
        "a silence or a stretch of minutes without trades, the rows named and counted "
        "are the trades on either side of it, or the one trade beside it at the start "
        "or end of the day.",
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
            f"({which}). For these the rules cannot tell a file cut short from a quiet "
            "market. `silence`, where it can be checked, lists a stretch of more than "
            "five minutes without a trade at either end of the day; a shorter one goes "
            "unnoticed. A wrong side, or a wrong price or quantity whose quote amount "
            "was changed to match, passes if it looks plausible.",
        ]
    lines += ["", "## Result", ""] + _table(audits)
    none = _none(len(read))
    lines += ["", "## Failures", ""] + _capped(_failures(audits), "rules.csv", none)
    lines += ["", "## Listed (worth knowing, not faults)", ""] + _listings(audits, none)
    lines += learned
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
    lines += ["", "## What each rule checks", ""]
    lines += [f"- {rule}: {MEANINGS[rule]}" for rule in RULES]
    return lines + ["", f"No rule checks {UNCHECKED}."]
