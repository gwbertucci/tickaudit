"""The audit command, its report and how it runs days together."""

import csv
import multiprocessing
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import WINDOWS, make_day, unix_only

from tickaudit import audit, cli, report
from tickaudit.result import RuleResult

CROSS = ["agg_ids", "agg_values", "candle_values", "candle_minutes"]
RULES = [
    "trade_ids", "time_order", "time_in_day", "positive", "quote_amount", "grid",
    "silence", *CROSS,
]
DAYS = ["2026-07-01", "2026-08-01", "2026-09-01"]


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _trades(root, day="2026-07-01"):
    return root / "spot/daily/trades/AAAUSDT" / f"AAAUSDT-trades-{day}.csv"


def _edit(path, edits):
    """`edits` maps a row to {column: new text}."""
    lines = path.read_text().splitlines()
    for row, changes in edits.items():
        fields = lines[row].split(",")
        for column, text in changes.items():
            fields[column] = text
        lines[row] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")


def _run(root, out, *extra):
    return cli.main(["audit", str(root), "--out", str(out), *extra])


def test_ledger_adds_up(tmp_path):
    data = make_day(tmp_path / "data")
    make_day(data, day="2026-08-01")
    _edit(_trades(data), {5: {1: "-1.00000000"}})  # breaks positive and quote_amount
    assert _run(data, tmp_path / "out") == 0
    lines = _rows(tmp_path / "out/ledger.csv")
    assert list(lines[0])[:5] == ["pair", "day", "rows_read", "rows_flagged", "rows_clean"]
    for line in lines:
        assert int(line["rows_read"]) == 600
        assert int(line["rows_flagged"]) + int(line["rows_clean"]) == 600
    bad = lines[0]
    assert bad["positive"] == bad["quote_amount"] == "1"
    each = sum(int(bad[rule] or 0) for rule in RULES)
    assert 1 <= int(bad["rows_flagged"]) < each
    assert lines[1]["rows_flagged"] == "0"


def test_listed_rows_are_not_flagged(tmp_path):
    data = make_day(tmp_path / "data", views=("trades",))
    lines = _trades(data).read_text().splitlines()
    for row in range(300, 600):  # ten minutes of silence before row 300
        fields = lines[row].split(",")
        fields[4] = str(int(fields[4]) + 600_000_000)
        lines[row] = ",".join(fields)
    _trades(data).write_text("\n".join(lines) + "\n")
    assert _run(data, tmp_path / "out") == 0
    line = _rows(tmp_path / "out/ledger.csv")[0]
    assert (line["rows_flagged"], line["silence"], line["agg_ids"]) == ("0", "0", "")
    silence = [r for r in _rows(tmp_path / "out/rules.csv") if r["rule"] == "silence"][0]
    # The ten minutes, and the rest of the day after the last trade.
    assert (silence["status"], silence["spans"], silence["rows_covered"]) == ("listed", "2", "3")
    flag = _rows(tmp_path / "out/flags.csv")[0]
    assert list(flag) == ["pair", "day", "rule", "status", "first_row", "last_row", "detail"]
    assert (flag["status"], flag["first_row"], flag["last_row"]) == ("listed", "299", "300")
    summary = (tmp_path / "out/summary.md").read_text()
    assert "## Listed" in summary and "no trade for" in summary


def test_trades_only_folder(tmp_path):
    data = make_day(tmp_path / "data", views=("trades",))
    assert _run(data, tmp_path / "out") == 0
    status = {r["rule"]: r["status"] for r in _rows(tmp_path / "out/rules.csv")}
    assert list(status) == RULES
    assert [status[rule] for rule in CROSS] == ["missing"] * 4
    summary = (tmp_path / "out/summary.md").read_text()
    assert "cannot tell a file cut short from a quiet market" in summary
    assert "`silence`, where it can be checked, lists" in summary
    assert "a shorter one goes unnoticed" in summary
    assert "not checked: " in summary and "agg_ids" in summary
    assert "clean" not in summary.lower() and "all 11 rules passed" not in summary
    assert "count from 0" in summary and "left out" not in summary


def test_a_missing_rule_is_never_a_pass(tmp_path):
    data = make_day(tmp_path / "data", n=5000, whole_day=True, views=("trades",))
    assert _run(data, tmp_path / "out") == 0
    summary = (tmp_path / "out/summary.md").read_text()
    assert "all 11 rules passed" not in summary
    assert "no failure in the 7 rules checked; not checked: agg_ids" in summary


def test_all_three_views_do_not_say_cut_short(tmp_path):
    data = make_day(tmp_path / "data", n=5000, whole_day=True)
    assert _run(data, tmp_path / "out") == 0
    summary = (tmp_path / "out/summary.md").read_text()
    assert "all 11 rules passed" in summary and "cut short" not in summary
    assert len(summary.split("## What each rule checks")[0].rstrip().splitlines()) < 30


def _set(path, column, value):
    """Every line with `value` in this column; a function is given the line's number."""
    lines = [line.split(",") for line in path.read_text().splitlines()]
    for i, fields in enumerate(lines):
        fields[column] = str(value(i) if callable(value) else value)
    path.write_text("".join(",".join(fields) + "\n" for fields in lines))


def _reverse(path):
    path.write_text("".join(reversed(path.read_text().splitlines(keepends=True))))


# What report.UNCHECKED and the README say that no rule checks, a change of each.
NOT_CHECKED = {
    "aggregated numbers all the same": lambda t, a, c: _set(a, 0, 7),
    "aggregated numbers random": lambda t, a, c: _set(a, 0, lambda i: i * 7919 % 1000),
    "best match in the trades": lambda t, a, c: _set(t, 6, False),
    "best match in the aggregated trades": lambda t, a, c: _set(a, 7, False),
    "closing times": lambda t, a, c: _set(c, 6, 0),
    "last column of the candles": lambda t, a, c: _set(c, 11, lambda i: i * 1.5),
    "order of the aggregated trades": lambda t, a, c: _reverse(a),
    "order of the candles": lambda t, a, c: _reverse(c),
    "opening time within its minute": lambda t, a, c: _edit(
        c, {5: {0: str(int(c.read_text().splitlines()[5].split(",")[0]) + 59_999_999)}}
    ),
}


@pytest.mark.parametrize("change", NOT_CHECKED)
def test_what_no_rule_checks_is_said(tmp_path, change):
    data = make_day(tmp_path / "data", n=5000, whole_day=True)
    daily, name = data / "spot/daily", f"AAAUSDT-{{}}-{DAYS[0]}.csv"
    files = (
        _trades(data),
        daily / "aggTrades/AAAUSDT" / name.format("aggTrades"),
        daily / "klines/AAAUSDT/1m" / name.format("1m"),
    )
    before = [path.read_text() for path in files]
    NOT_CHECKED[change](*files)
    assert [path.read_text() for path in files] != before
    assert _run(data, tmp_path / "out") == 0
    summary = (tmp_path / "out/summary.md").read_text()
    assert "all 11 rules passed" in summary
    last = _section(summary, "What each rule checks")
    assert last.endswith(f"No rule checks {report.UNCHECKED}.")


def test_bad_file_does_not_stop_the_rest(tmp_path):
    data = tmp_path / "data"
    for day in DAYS:
        make_day(data, day=day)
    good = _trades(data, DAYS[1])
    broken = good.with_suffix(".zip")
    with zipfile.ZipFile(broken, "w") as archive:
        archive.write(good, good.name)
    broken.write_bytes(broken.read_bytes()[:200])
    good.unlink()
    assert _run(data, tmp_path / "out") == 1
    lines = _rows(tmp_path / "out/ledger.csv")
    assert [line["rows_read"] for line in lines] == ["600", "", "600"]
    assert {lines[1][k] for k in ["rows_flagged", "rows_clean", *RULES]} == {""}
    assert broken.name in lines[1]["error"]
    rules = [r for r in _rows(tmp_path / "out/rules.csv") if r["day"] == DAYS[1]]
    assert [r["status"] for r in rules] == ["missing"] * 11
    assert {r["spans"] + r["rows_covered"] + r["spans_written"] for r in rules} == {""}
    summary = (tmp_path / "out/summary.md").read_text()
    assert "## Unreadable files" in summary and broken.name in summary
    assert "1 pair-day was not audited" in summary
    unchecked = summary.split("## Could not be checked")[1].split("##")[0]
    assert "every rule" in unchecked and "None." not in unchecked


def test_unreadable_aggtrades_beside_good_trades(tmp_path):
    data = make_day(tmp_path / "data")
    aggs = data / "spot/daily/aggTrades/AAAUSDT/AAAUSDT-aggTrades-2026-07-01.csv"
    aggs.write_text("")
    assert _run(data, tmp_path / "out") == 1
    line = _rows(tmp_path / "out/ledger.csv")[0]
    assert line["rows_read"] == "" and aggs.name in line["error"]
    hint = "(move this file away to audit the pair-day without it)"
    assert line["error"].endswith(f"the file is empty {hint}")
    assert line["error"] in (tmp_path / "out/summary.md").read_text()
    aggs.unlink()  # as the message says
    assert _run(data, tmp_path / "out") == 0


def test_text_from_a_damaged_file_is_quoted_in_the_report(tmp_path):
    data = make_day(tmp_path / "data", views=("trades",))
    lines = _trades(data).read_text().splitlines()
    lines[3] = "**sound**\x1b[31m\x07"
    _trades(data).write_text("\n".join(lines) + "\n")
    assert _run(data, tmp_path / "out") == 1
    for name in report.FILES[:4]:
        text = (tmp_path / "out" / name).read_text()
        assert text.replace("\n", "").isprintable(), name
    summary = (tmp_path / "out/summary.md").read_text()
    said = _rows(tmp_path / "out/ledger.csv")[0]["error"]
    assert "not the expected CSV: '" in said and "**sound**\\x1b[31m\\x07'" in said
    assert f"- AAAUSDT {DAYS[0]}: {said}\n" in summary


def test_an_error_nobody_foresaw_is_quoted_too(tmp_path, monkeypatch):
    make_day(tmp_path, views=("trades",))
    monkeypatch.setattr(audit, "_audit_day", _says_too_much)
    error = audit.audit_folder(tmp_path)[0].error
    assert error.startswith("ValueError: 'sound\\x1b[31m x") and len(error) < 250


def _says_too_much(root, pair, day):
    raise ValueError("sound\x1b[31m " + "x" * 5000)


def test_exit_status(tmp_path, capsys):
    data = make_day(tmp_path / "data")
    _edit(_trades(data), {5: {1: "-1.00000000"}})
    assert _run(data, tmp_path / "out") == 0
    printed = capsys.readouterr().out
    assert "1 pair-day" in printed and "1 with failures" in printed
    assert "summary.md" in printed and len(printed.splitlines()) <= 4


def test_the_terminal_says_what_is_listed_and_not_checked(tmp_path, capsys):
    data = make_day(tmp_path / "data", n=5000, whole_day=True)
    assert _run(data, tmp_path / "out") == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "1 pair-day, 0 with failures" and len(printed) == 2
    make_day(data, day=DAYS[1], n=5000, whole_day=True, views=("trades", "aggTrades"))
    assert _run(data, tmp_path / "out") == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[1] == "1 with rules that could not be checked: see the summary"
    make_day(data, day=DAYS[2], views=("trades",))  # ends long before midnight
    assert _run(data, tmp_path / "out") == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "3 pair-days, 0 with failures"
    assert printed[1] == (
        "1 with something listed, 2 with rules that could not be checked: see the summary"
    )


def test_the_help_of_audit_says_the_exit_statuses(capsys):
    assert cli.main(["audit", "--help"]) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "0 when the audit was done, even where rules failed" in said
    assert "1 when a pair-day could not be audited or has no trades file" in said
    assert "2 for wrong use, which includes a folder" in said


def _lost(data, days, views=("aggTrades",), pair="AAAUSDT"):
    """Pair-days that have other files and no trades file."""
    for day in days:
        make_day(data, pair=pair, day=day, n=2, views=views)


def test_a_pair_day_without_its_trades_file_is_named(tmp_path, capsys):
    data = make_day(tmp_path / "data")
    _lost(data, DAYS[1:2], ("aggTrades", "klines"))
    _lost(data, DAYS[:1], ("klines",), "BBBUSDT")
    assert _run(data, tmp_path / "out") == 1
    names = f"AAAUSDT {DAYS[1]}, BBBUSDT {DAYS[0]}"
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "1 pair-day, 0 with failures"
    assert f"2 more have no trades file and were not audited: {names}" in printed
    top = (tmp_path / "out/summary.md").read_text().split("Audited: ")[0]
    assert "Found: 1 pair-day (" in top
    assert (
        "No trades file was found for 2 more pair-days, which have aggregated trades or "
        f"candles: {names}. They were not audited, and nothing below covers them."
    ) in top
    assert [line["day"] for line in _rows(tmp_path / "out/ledger.csv")] == DAYS[:1]

    (data / "spot/daily/klines/BBBUSDT/1m" / f"BBBUSDT-1m-{DAYS[0]}.csv").unlink()
    assert _run(data, tmp_path / "out") == 1
    printed = capsys.readouterr().out
    assert f"1 more has no trades file and was not audited: AAAUSDT {DAYS[1]}\n" in printed
    summary = (tmp_path / "out/summary.md").read_text()
    assert "for 1 more pair-day, which has" in summary and "nothing below covers it." in summary


def test_at_most_thirty_pair_days_without_a_trades_file_are_named(tmp_path, capsys):
    data = make_day(tmp_path / "data")
    _lost(data, [f"2025-01-{i:02}" for i in range(1, 32)] + ["2025-02-01"])
    assert _run(data, tmp_path / "out") == 1
    for text in (capsys.readouterr().out, (tmp_path / "out/summary.md").read_text()):
        assert "AAAUSDT 2025-01-30 and 2 more" in text and "2025-01-31" not in text


@unix_only
def test_a_folder_without_any_trades_file_is_refused(tmp_path, capsys):
    data = make_day(tmp_path / "data", views=("aggTrades",))
    assert _run(data, tmp_path / "out") == 2
    assert "no pair-days with a trades file" in capsys.readouterr().err
    make_day(data, pair="BBBUSDT")
    folder = data / "spot/daily/aggTrades/AAAUSDT"
    folder.chmod(0)
    try:
        assert _run(data, tmp_path / "out") == 2
    finally:
        folder.chmod(0o755)
    said = capsys.readouterr().err
    assert "aggTrades/AAAUSDT: cannot be listed" in said and len(said.splitlines()) == 1
    assert not (tmp_path / "out").exists()


def test_default_out_is_reports(tmp_path, monkeypatch):
    make_day(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["audit", "data"]) == 0
    assert (tmp_path / "reports/summary.md").is_file()


def test_output_never_lands_in_data(tmp_path):
    data = make_day(tmp_path / "data")
    link = tmp_path / "link"
    link.symlink_to(data)
    below = tmp_path / "below"  # a link to a folder inside the data folder
    below.symlink_to(data / "spot")
    for out in (
        data, data / "reports", link / "reports", data / "spot/../reports", below / "reports"
    ):
        assert _run(data, out) == 2
    assert _run(link, data / "reports") == 2
    assert not (data / "reports").exists() and not (data / "summary.md").exists()


def test_wrong_use(tmp_path):
    (tmp_path / "empty").mkdir()
    assert _run(tmp_path / "empty", tmp_path / "out") == 2
    assert _run(tmp_path / "nowhere", tmp_path / "out") == 2
    data = make_day(tmp_path / "data")
    (tmp_path / "file").write_text("x")
    assert _run(data, tmp_path / "file") == 2
    assert cli.main(["audit"]) == 2
    assert not (tmp_path / "out").exists()


def test_stale_files_are_removed_and_others_left(tmp_path):
    data = make_day(tmp_path / "data")
    out = tmp_path / "out"
    out.mkdir()
    for name in ("leads.csv", "days.csv", "notes.txt", "ledger.csv"):
        (out / name).write_text("earlier")
    assert _run(data, out) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "flags.csv", "ledger.csv", "notes.txt", "rules.csv", "summary.md"
    ]
    assert (out / "notes.txt").read_text() == "earlier"


def test_writing_does_not_follow_a_link_out_of_the_folder(tmp_path):
    data = make_day(tmp_path / "data")
    out = tmp_path / "out"
    out.mkdir()
    kept = _trades(data).read_text()
    (out / "flags.csv").symlink_to(_trades(data))
    assert _run(data, out) == 0
    assert _trades(data).read_text() == kept


def test_span_cap_keeps_true_counts(tmp_path, monkeypatch):
    data = make_day(tmp_path / "data", views=("trades",))
    _edit(_trades(data), {row: {2: "0.00000000"} for row in range(10, 100, 10)})
    monkeypatch.setattr(audit, "MAX_SPANS", 2)
    day = audit._audit_day(data, "AAAUSDT", "2026-07-01")
    result = {r.rule: r for r in day.results}["positive"]
    assert list(result.spans["first_row"]) == [10, 20]
    assert (day.spans["positive"], day.covered["positive"]) == (9, 9)
    assert day.flagged.dtype == bool and len(day.flagged) == 600
    assert day.flagged[90] and not day.flagged[91]
    report.write([day], tmp_path / "out")
    line = [r for r in _rows(tmp_path / "out/rules.csv") if r["rule"] == "positive"][0]
    assert (line["spans"], line["rows_covered"], line["spans_written"]) == ("9", "9", "2")
    ledger = _rows(tmp_path / "out/ledger.csv")[0]
    assert ledger["positive"] == "9" and int(ledger["rows_flagged"]) >= 9
    summary = (tmp_path / "out/summary.md").read_text()
    assert "9 spans" in summary and "only the first 2" in summary


def _raises_on_august(root, pair, day):
    if day == DAYS[1]:
        raise ZeroDivisionError("made to fail")
    return audit.DayAudit(pair, day, 1, [], None)


def _dies_on_august(root, pair, day):
    if day == DAYS[1]:
        os._exit(7)
    return audit.DayAudit(pair, day, 1, [], None)


def _first_day_last(root, pair, day):
    time.sleep(1.5 if day == DAYS[0] else 0)
    return audit.DayAudit(pair, day, 1, [], None)


@pytest.mark.parametrize(
    "broken, said",
    [(_raises_on_august, "ZeroDivisionError: 'made to fail'"), (_dies_on_august, "exit code 7")],
)
def test_a_crash_in_one_day(tmp_path, monkeypatch, broken, said):
    for day in DAYS:
        make_day(tmp_path, day=day, views=("trades",))
    monkeypatch.setattr(audit, "_audit_day", broken)
    audits = audit.audit_folder(tmp_path)
    assert [a.day for a in audits] == DAYS
    assert [a.error is None for a in audits] == [True, False, True]
    assert said in audits[1].error
    assert _run(tmp_path, tmp_path.parent / (tmp_path.name + "-out")) == 1
    summary = (tmp_path.parent / (tmp_path.name + "-out") / "summary.md").read_text()
    assert said in summary and "## Days that could not be audited" in summary


def test_results_are_sorted_whatever_finishes_first(tmp_path, monkeypatch):
    for day in DAYS:
        make_day(tmp_path, day=day, views=("trades",))
    monkeypatch.setattr(audit, "_audit_day", _first_day_last)
    assert [a.day for a in audit.audit_folder(tmp_path)] == DAYS


def test_pairs_and_days_can_be_chosen(tmp_path):
    for pair in ("AAAUSDT", "BBBUSDT"):
        for day in DAYS[:2]:
            make_day(tmp_path, pair=pair, day=day, views=("trades",))
    audits = audit.audit_folder(tmp_path, pairs=["BBBUSDT"], days=[DAYS[1]])
    assert [(a.pair, a.day, a.rows) for a in audits] == [("BBBUSDT", DAYS[1], 600)]


@pytest.mark.parametrize(
    "waiting, running, start",
    [
        ([1, 1, 1, 1, 1, 1], [], [0, 1, 2, 3]),  # never more than four
        ([1, 1, 1], [1, 1, 1], [0]),
        ([6, 5, 4], [], [0, 2]),  # together at most the budget; 4 fits beside 6
        ([4], [6], [0]),  # exactly the budget
        ([5], [6], []),
        ([11, 1], [], [0]),  # over the budget: alone
        ([11], [1], []),
        ([1], [11], []),
        ([1, 11], [], [0]),
    ],
)
def test_memory_limit(waiting, running, start):
    assert audit._to_start(waiting, running, budget=10) == start


def test_estimate_uses_the_uncompressed_size(tmp_path):
    make_day(tmp_path, views=("trades",))
    plain = _trades(tmp_path)
    size = plain.stat().st_size
    before = audit._estimate(tmp_path, "AAAUSDT", "2026-07-01")
    assert before == audit.BASE_BYTES + audit.PEAK_PER_BYTE * size
    with zipfile.ZipFile(plain.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(plain, plain.name)
    plain.unlink()
    assert audit._estimate(tmp_path, "AAAUSDT", "2026-07-01") == before


def test_summary_stays_bounded_when_everything_is_wrong(tmp_path):
    spans = pd.DataFrame(
        {"first_row": range(50), "last_row": range(50), "detail": ["x" * 2000] * 50}
    )
    audits = []
    for i in range(500):
        results = [RuleResult(rule, "fail", spans, "n " * 1000) for rule in RULES]
        counts = dict.fromkeys(RULES, 50)
        audits.append(
            audit.DayAudit(f"P{i:03}", DAYS[0], 100, results, None, counts, counts)
        )
        audits.append(audit.DayAudit(f"Q{i:03}", DAYS[0], 0, [], "y\n" * 5000))
    report.write(audits, tmp_path)
    summary = (tmp_path / "summary.md").read_text()
    assert len(summary) < 100_000 and len(summary.splitlines()) < 500
    assert "left out" in summary


def test_a_long_table_keeps_the_doubtful_days(tmp_path):
    """Failed or not audited, then listed or not checked in full, then passed."""
    spans = pd.DataFrame({"first_row": [0], "last_row": [1], "detail": ["x"]})

    def day(pair, status, rule="silence", note=""):
        results = [RuleResult("positive", "pass", spans[:0], "")]
        results.append(RuleResult(rule, status, spans, note))
        spanned, covered = {"positive": 0, rule: 1}, {"positive": 0, rule: 2}
        return audit.DayAudit(pair, DAYS[0], 100, results, None, spanned, covered)

    doubtful = [
        day("X1", "listed"),
        day("X2", "missing", "agg_ids"),
        day("X3", "pass", "grid", "Inferred steps: price 0.01, quantity unknown."),
        day("X4", "fail", "trade_ids"),
        audit.DayAudit("X5", DAYS[0], 0, [], "empty", unreadable=True),
    ]
    sound = [day(f"P{i:02}", "pass") for i in range(65)]

    def shown(audits):
        report.write(audits, tmp_path)
        table = _section((tmp_path / "summary.md").read_text(), "Result")
        return [line.split()[1] for line in table.splitlines()[2:] if line[0:1] == "|"]

    assert shown(sound + doubtful) == [f"P{i:02}" for i in range(55)] + [
        "X1", "X2", "X3", "X4", "X5"
    ]
    # Where not even the doubtful ones fit, those that failed do.
    listed = [day(f"L{i:02}", "listed") for i in range(65)]
    assert shown(listed + doubtful)[-2:] == ["X4", "X5"]


def test_a_cut_listing_is_stated_as_cut(tmp_path):
    spans = pd.DataFrame({"first_row": [0], "last_row": [1], "detail": ["quiet"]})
    day = audit.DayAudit(
        "AAAUSDT", DAYS[0], 100, [RuleResult("silence", "listed", spans, "why")], None,
        {"silence": 123_456}, {"silence": 100},
    )
    report.write([day], tmp_path)
    summary = (tmp_path / "summary.md").read_text()
    assert "123,456 spans" in summary and "only the first 1 of the 123,456" in summary


@pytest.fixture
def locked():
    """Take permissions from a folder or file, and give them back afterwards."""
    taken = []

    def lock(path, mode=0):
        if WINDOWS:
            pytest.skip("needs Unix permissions")
        taken.append((path, path.stat().st_mode))
        path.chmod(mode)

    yield lock
    for path, mode in reversed(taken):
        path.chmod(mode)


@pytest.mark.parametrize(
    "folder", ["spot/daily/klines/BBBUSDT/1m", "spot/daily/aggTrades/BBBUSDT"]
)
def test_one_unreadable_view_folder_costs_only_its_pair(tmp_path, locked, folder):
    data = make_day(tmp_path / "data")
    make_day(data, pair="BBBUSDT")
    locked(data / folder)
    assert _run(data, tmp_path / "out") == 1
    lines = _rows(tmp_path / "out/ledger.csv")
    assert [line["rows_read"] for line in lines] == ["600", ""]
    assert lines[1]["error"].startswith(folder + "/BBBUSDT-")
    assert lines[1]["error"].endswith("cannot be looked for: Permission denied")
    assert str(tmp_path) not in (tmp_path / "out/summary.md").read_text()


def test_an_unlistable_trades_folder_stops_before_auditing(tmp_path, locked, capsys):
    data = make_day(tmp_path / "data")
    make_day(data, pair="BBBUSDT")
    locked(data / "spot/daily/trades/BBBUSDT")
    assert _run(data, tmp_path / "out") == 2
    said = capsys.readouterr().err
    assert len(said.splitlines()) == 1
    assert "trades/BBBUSDT" in said and "cannot be listed: Permission denied" in said
    assert not (tmp_path / "out").exists()


def test_an_estimate_that_cannot_be_made_is_zero(tmp_path, locked):
    make_day(tmp_path)
    locked(tmp_path / "spot/daily/klines/AAAUSDT")
    assert audit._estimate(tmp_path, "AAAUSDT", DAYS[0]) == 0


def test_an_os_error_in_a_day_carries_no_path(tmp_path, monkeypatch):
    make_day(tmp_path, views=("trades",))
    monkeypatch.setattr(audit, "_audit_day", _cannot_open)
    error = audit.audit_folder(tmp_path)[0].error
    assert error == "FileNotFoundError: No such file or directory"


def _cannot_open(root, pair, day):
    open(root / "not there")


def test_an_output_folder_that_is_a_loop_of_links(tmp_path, capsys):
    data = make_day(tmp_path / "data")
    (tmp_path / "one").symlink_to(tmp_path / "two")
    (tmp_path / "two").symlink_to(tmp_path / "one")
    for out in (tmp_path / "one", tmp_path / "one" / "below"):
        assert _run(data, out) == 2
        said = capsys.readouterr().err
        assert len(said.splitlines()) == 1 and "--out" in said and "cannot be" in said


def _never_audit(*args, **kwargs):
    raise AssertionError("audited although the report cannot be written")


@pytest.mark.parametrize(
    "case", ["read only", "under read only", "under a file", "flags.csv", "leads.csv"]
)
def test_an_output_folder_that_cannot_be_written(tmp_path, monkeypatch, capsys, locked, case):
    data = make_day(tmp_path / "data")
    out = tmp_path / "out"
    if case in ("read only", "under read only"):
        out.mkdir()
        locked(out, 0o555)
        out = out / "sub" if case == "under read only" else out
    elif case == "under a file":
        out.write_text("x")
        out = out / "sub"
    else:
        (out / case).mkdir(parents=True)
    monkeypatch.setattr(audit, "audit_folder", _never_audit)
    assert _run(data, out) == 2
    said = capsys.readouterr().err
    assert len(said.splitlines()) == 1 and "--out" in said


def test_a_write_that_fails_afterwards_is_one_line(tmp_path, monkeypatch, capsys):
    data = make_day(tmp_path / "data")

    def full(audits, out, **how):
        raise OSError(28, "No space left on device", str(out / "flags.csv"))

    monkeypatch.setattr(report, "write", full)
    assert _run(data, tmp_path / "out") == 1
    said = capsys.readouterr().err
    assert len(said.splitlines()) == 1 and "No space left on device" in said


@pytest.mark.parametrize(
    "link",
    ["spot", "spot/daily", "spot/daily/klines", "spot/daily/aggTrades/AAAUSDT",
     "spot/daily/klines/AAAUSDT/1m"],
)
def test_output_never_lands_behind_a_link_in_the_data(tmp_path, link):
    data = make_day(tmp_path / "data")
    real = tmp_path / "elsewhere"
    (data / link).rename(real)
    (data / link).symlink_to(real)
    assert _run(data, real / "reports") == 2
    assert _run(data, real) == 2
    assert not (real / "reports").exists() and not (real / "summary.md").exists()
    assert _run(data, tmp_path / "out") == 0


def _listed(pair, note):
    spans = pd.DataFrame({"first_row": [0], "last_row": [1], "detail": ["quiet"]})
    return audit.DayAudit(
        pair, DAYS[0], 100, [RuleResult("candle_minutes", "listed", spans, note)], None,
        {"candle_minutes": 1}, {"candle_minutes": 2},
    )


def test_a_shared_note_does_not_read_as_a_total(tmp_path):
    note = "Minutes with no trades: 152."
    report.write([_listed("AAAUSDT", note)], tmp_path)
    one = (tmp_path / "summary.md").read_text()
    assert f"\n{note}\n" in one and "The same for each" not in one
    report.write([_listed("AAAUSDT", note), _listed("BBBUSDT", note)], tmp_path)
    two = (tmp_path / "summary.md").read_text()
    assert f"The same for each of these pair-days: {note}" in two
    assert two.count("152") == 1


def test_a_shared_reason_for_not_checking_does_not_read_as_a_total(tmp_path):
    def day(pair):
        results = [RuleResult("grid", "missing", pd.DataFrame(), "Rows off: 7.")]
        return audit.DayAudit(pair, DAYS[0], 100, results, None)

    report.write([day("AAAUSDT"), day("BBBUSDT")], tmp_path)
    summary = (tmp_path / "summary.md").read_text()
    assert "The same for each of these pair-days: Rows off: 7." in summary


def _section(summary, title):
    return summary.split(f"## {title}")[1].split("\n## ")[0].strip()


def test_found_and_audited_and_no_bare_none(tmp_path):
    bad = audit.DayAudit("BBBUSDT", DAYS[0], 0, [], "empty", unreadable=True)
    good = audit.DayAudit("AAAUSDT", DAYS[0], 100, [], None)
    report.write([good, bad], tmp_path)
    summary = (tmp_path / "summary.md").read_text()
    assert "Found: 2 pair-days" in summary
    assert "Audited: 1 of them, 100 trades read." in summary
    assert _section(summary, "Failures") == "None in the 1 pair-day audited."
    assert _section(summary, "Listed") .endswith("None in the 1 pair-day audited.")
    report.write([bad], tmp_path)
    summary = (tmp_path / "summary.md").read_text()
    assert "Audited: none of them" in summary
    assert _section(summary, "Failures") == "No pair-day was audited."
    assert _section(summary, "Listed").endswith("No pair-day was audited.")


def test_rows_of_a_gap_are_explained_at_the_top(tmp_path):
    report.write([], tmp_path)
    top = (tmp_path / "summary.md").read_text().split("## Result")[0]
    assert "on either side of it, or the one trade beside it at the start or end" in top


def test_long_notes_are_cut_at_a_word_but_not_the_grid_note(tmp_path):
    note = "word " * 200 + "the end."
    results = [
        RuleResult(rule, "missing", pd.DataFrame(), note) for rule in ("grid", "positive")
    ]
    report.write([audit.DayAudit("AAAUSDT", DAYS[0], 100, results, None)], tmp_path)
    lines = (tmp_path / "summary.md").read_text().splitlines()
    grid = [line for line in lines if line.startswith("- grid")][0]
    other = [line for line in lines if line.startswith("- positive")][0]
    assert grid.endswith("word the end.")
    assert other.endswith("word ... (rules.csv has the full note)")


@pytest.mark.parametrize(
    "kept, said",
    [(5, "  - and 2 more spans in flags.csv"),
     (4, "  - and 2 more spans; flags.csv has the first 4")],
)
def test_more_spans_say_where_they_are(tmp_path, kept, said):
    spans = pd.DataFrame(
        {"first_row": range(kept), "last_row": range(kept), "detail": ["x"] * kept}
    )
    results = [RuleResult("positive", "fail", spans, "")]
    counts = {"positive": 5}
    day = audit.DayAudit("AAAUSDT", DAYS[0], 100, results, None, counts, counts)
    report.write([day], tmp_path)
    assert said in (tmp_path / "summary.md").read_text().splitlines()


def _sleeps(root, pair, day):
    (root / f"started-{day}").write_text("")
    time.sleep(30)


def test_an_interrupted_audit_leaves_no_worker(tmp_path, monkeypatch):
    for day in DAYS:
        make_day(tmp_path, day=day, views=("trades",))
    monkeypatch.setattr(audit, "_audit_day", _sleeps)

    def interrupted(pipes):
        raise KeyboardInterrupt

    monkeypatch.setattr(audit, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        audit.audit_folder(tmp_path)
    for child in multiprocessing.active_children():
        child.join(5)
    assert multiprocessing.active_children() == []


@unix_only
def test_ctrl_c_ends_with_one_line(tmp_path):
    for day in DAYS:
        make_day(tmp_path / "data", day=day, views=("trades",))
    tests = Path(__file__).parent
    script = (
        f"import sys; sys.path[:0] = [{str(tests.parent / 'src')!r}, {str(tests)!r}]\n"
        # A shell's background job starts with Ctrl-C ignored, and hands that on.
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "import test_audit\n"
        "from tickaudit import audit, cli\n"
        "audit._audit_day = test_audit._sleeps\n"
        "sys.exit(cli.main(['audit', 'data', '--out', 'out']))\n"
    )
    command = subprocess.Popen(
        [sys.executable, "-B", "-c", script], cwd=tmp_path, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.time() + 30
        while len(list((tmp_path / "data").glob("started-*"))) < len(DAYS):
            assert time.time() < deadline and command.poll() is None
            time.sleep(0.05)
        os.killpg(command.pid, signal.SIGINT)  # as a terminal does: to the workers too
        out, err = command.communicate(timeout=20)
    finally:
        if command.poll() is None:
            os.killpg(command.pid, signal.SIGKILL)
    assert (command.returncode, out, err) == (130, "", "tickaudit: stopped\n")


def _leads(n):
    return pd.DataFrame(
        {
            "pair": "AAAUSDT", "day": DAYS[0], "row": range(n), "id": range(100, 100 + n),
            "score": [0.9 + i / 1000 for i in range(n)],
            "reasons": ["" if i == n - 1 else f"reason {i}" for i in range(n)],
        }
    )


def _day_leads(pairs):
    """Three leads for each pair, the highest one not first."""
    rows = [
        (pair, DAYS[0], row, 100 + row, score, "" if score == 0.93 else f"why {row}")
        for pair in pairs
        for row, score in ((1, 0.91), (2, 0.93), (3, 0.92))
    ]
    columns = ["pair", "day", "row", "id", "score", "reasons"]
    return pd.DataFrame(rows, columns=columns)


def _audits(pairs):
    none = np.zeros(100, bool)
    return [audit.DayAudit(p, DAYS[0], 100, [], None, flagged=none) for p in pairs]


def test_the_summary_shows_the_highest_lead_of_each_pair_day(tmp_path):
    pairs = [f"P{i:02}" for i in range(33)]
    leads = _day_leads(pairs).iloc[::-1]  # the order shown is pair and day
    report.write(_audits(pairs), tmp_path, leads=leads)
    said = _section((tmp_path / "summary.md").read_text(), "Leads from the learned")
    rows = [line for line in said.splitlines() if line.startswith("- P")]
    assert rows[0] == "- P00 2026-07-01, row 2, trade id 102, score 0.93000000"
    assert [line.split()[1] for line in rows] == pairs[:30]
    assert said.count("  - no feature raised the score") == 30 and "why 3" not in said
    assert "99 leads; leads.csv has them all" in said
    assert "of each pair-day that has any, for the first 30 of them. A score" in said
    assert "3 more pair-days with leads left out here" in said
    assert "upwards for a purchase by the taker and downwards for a sale" in said
    assert len(_rows(tmp_path / "leads.csv")) == 99
    report.write(_audits(pairs[:2]), tmp_path, leads=_day_leads(pairs[:2]))
    summary = (tmp_path / "summary.md").read_text()
    assert "left out here" not in summary and "for the first" not in summary
    assert "of each pair-day that has any. A score" in summary


def test_each_day_of_a_pair_has_its_highest_lead_shown(tmp_path):
    second = _day_leads(["AAAUSDT"]).assign(day=DAYS[1])
    leads = pd.concat([_day_leads(["AAAUSDT"]), second], ignore_index=True)
    none = np.zeros(100, bool)
    audits = [
        audit.DayAudit("AAAUSDT", day, 100, [], None, flagged=none) for day in DAYS[:2]
    ]
    report.write(audits, tmp_path, leads=leads)
    lines = (tmp_path / "summary.md").read_text().splitlines()
    rows = [line.split()[2] for line in lines if line.startswith("- AAAUSDT 2026")]
    assert rows == [f"{day}," for day in DAYS[:2]]


def test_nothing_is_said_about_rows_where_there_are_no_leads(tmp_path):
    report.write(_audits(["AAAUSDT"]), tmp_path, leads=_day_leads([]))
    said = _section((tmp_path / "summary.md").read_text(), "Leads from the learned")
    assert said.endswith("No leads.") and "a rule flagged" not in said


def _scores(auc, pairs):
    return pd.DataFrame(
        {"pair": pairs, "day": DAYS[0], "auc": auc, "top_features": "x"}
    )


def test_a_long_day_check_shows_the_highest_scores_in_order(tmp_path):
    pairs = [f"P{i:03}" for i in range(70)]
    auc = [(i * 37 % 70) / 100 for i in range(70)]  # all different, in no order
    report.write([], tmp_path, day_scores=_scores(auc, pairs))
    said = _section((tmp_path / "summary.md").read_text(), "Day check")
    shown = [line.split()[1] for line in said.splitlines() if line.startswith("| P0")]
    assert shown == [p for p, score in zip(pairs, auc) if score >= 0.10]
    assert "10 pair-days left out of this table; days.csv has them all." in said
    assert "side by side in days.csv" in said and "only two days" not in said
    report.write([], tmp_path, day_scores=_scores(auc[:60], pairs[:60]))
    said = (tmp_path / "summary.md").read_text()
    assert "side by side here" in said and "left out of this table" not in said


@pytest.mark.parametrize("auc", [[0.9, 0.9], [0.9, np.nan]])
def test_a_pair_of_two_days_is_said_to_compare_them(tmp_path, auc):
    scores = _scores(auc, "AAAUSDT")
    scores.attrs["why"] = {("AAAUSDT", DAYS[0]): "x"} if np.isnan(auc[1]) else {}
    report.write([], tmp_path, day_scores=scores)
    summary = (tmp_path / "summary.md").read_text()
    assert "a score is one day compared with the other" in summary
    assert "each is compared" not in summary
