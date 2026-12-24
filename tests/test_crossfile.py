import time
from bisect import bisect
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from conftest import make_day

from tickaudit import crossfile, days

PAIR, DAY = "AAAUSDT", "2026-07-01"
NAMES = ["agg_ids", "agg_values", "candle_values", "candle_minutes"]
# Columns of the trades, aggTrades and klines files.
ID, PRICE, QTY, QUOTE, TIME, MAKER = 0, 1, 2, 3, 4, 5
A_PRICE, A_QTY, FIRST, LAST, A_TIME, A_MAKER = 1, 2, 3, 4, 5, 6
OPEN_TIME, HIGH, VOLUME, COUNT = 0, 2, 5, 8
MIDNIGHT = int(np.datetime64(DAY, "us").astype(np.int64))
MINUTE = 60_000_000
WHOLE = 6000  # enough trades to put one in every minute


def paths(root):
    daily = root / "spot" / "daily"
    return {
        "trades": daily / "trades" / PAIR / f"{PAIR}-trades-{DAY}.csv",
        "aggs": daily / "aggTrades" / PAIR / f"{PAIR}-aggTrades-{DAY}.csv",
        "klines": daily / "klines" / PAIR / "1m" / f"{PAIR}-1m-{DAY}.csv",
    }


def rows_of(path):
    return [line.split(",") for line in path.read_text().splitlines()]


def load(tmp_path, n=600, whole_day=False, unit="us", **edits):
    """A made-up day; `trades`, `aggs` and `klines` edit that file's rows of text."""
    make_day(tmp_path, n=n, whole_day=whole_day, unit=unit)
    for view, edit in edits.items():
        path = paths(tmp_path)[view]
        rows = rows_of(path)
        edit(rows)
        path.write_text("".join(",".join(row) + "\n" for row in rows))
    return days.read_day(tmp_path, PAIR, DAY)


def original(tmp_path, n=600, whole_day=False):
    """The same day before any edit, to say where the spans should be."""
    make_day(tmp_path / "original", n=n, whole_day=whole_day)
    return days.read_day(tmp_path / "original", PAIR, DAY)


def run(day):
    return {name: rule(day) for name, rule in crossfile.CROSS.items()}


def statuses(day):
    return {name: result.status for name, result in run(day).items()}


def spans(result):
    return list(zip(result.spans["first_row"], result.spans["last_row"]))


def details(result):
    return result.spans["detail"].tolist()


def plus(text, amount):
    return f"{Decimal(text) + Decimal(amount):.8f}"


def number(units):
    return f"{Decimal(int(units)).scaleb(-8).normalize():f}"


def clock(minute):
    return f"{np.datetime64(MIDNIGHT // MINUTE + int(minute), 'm')} UTC"


def agg_rows(day, k):
    """First and last row of aggregated trade k of an unedited day."""
    return int(day.aggs["first_id"][k]) - 1000, int(day.aggs["last_id"][k]) - 1000


def long_agg(day, size=3, after=20):
    sizes = day.aggs["last_id"] - day.aggs["first_id"] + 1
    return next(k for k in range(after, len(day.aggs)) if sizes[k] >= size)


def minute_of(day):
    return (day.trades["us"].to_numpy() - MIDNIGHT) // MINUTE


def minute_rows(day, m):
    rows = np.flatnonzero(minute_of(day) == m)
    return int(rows[0]), int(rows[-1])


def test_the_four_rules():
    assert list(crossfile.CROSS) == NAMES


@pytest.mark.parametrize("unit", ["us", "ms"])
def test_clean_day_passes(tmp_path, unit):
    day = load(tmp_path, WHOLE, whole_day=True, unit=unit)
    assert np.unique(minute_of(day)).tolist() == list(range(1440))
    assert len(day.candles) == 1440
    for name, result in run(day).items():
        assert (result.rule, result.status, result.note) == (name, "pass", "")
        assert list(result.spans.columns) == ["first_row", "last_row", "detail"]
        assert len(result.spans) == 0


def test_a_day_cut_short_in_both_files_is_listed(tmp_path):
    day = load(tmp_path)
    used = int(minute_of(day).max()) + 1
    results = run(day)
    assert [results[name].status for name in NAMES] == ["pass"] * 3 + ["listed"]
    result = results["candle_minutes"]
    assert spans(result) == [(599, 599)]
    assert details(result) == [
        f"no trades in {1440 - used} minutes from {clock(used)} to {clock(1439)}: "
        f"{1440 - used} candles absent, 0 empty"
    ]
    assert result.note == quiet_note(1440 - used, 0, 0)


@pytest.mark.parametrize(
    "gone, missing", [("aggs", ["agg_ids", "agg_values"]),
                      ("klines", ["candle_values", "candle_minutes"])]
)
def test_absent_view_is_missing(tmp_path, gone, missing):
    make_day(tmp_path, n=WHOLE, whole_day=True)
    paths(tmp_path)[gone].unlink()
    for name, result in run(days.read_day(tmp_path, PAIR, DAY)).items():
        assert result.status == ("missing" if name in missing else "pass")
        if name in missing:
            assert len(result.spans) == 0
            file = "aggregated trades" if gone == "aggs" else "candle"
            assert result.note == f"There is no {file} file for this pair-day."


def test_one_unit_is_enough(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)
    row = first + 1
    price = int(clean.trades["price"][row])

    def edit(rows):
        rows[row][PRICE] = plus(rows[row][PRICE], "0.00000001")

    result = run(load(tmp_path, WHOLE, True, trades=edit))["agg_values"]
    assert result.status == "fail"
    assert spans(result) == [(first, last)]
    assert details(result) == [
        f"aggregated trade {500 + k}: price is {number(price)} in aggTrades but "
        f"{number(price + 1)} on trade {1000 + row}"
    ]


def test_side_flip(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)
    sold = bool(clean.trades["maker"][first])
    m = int(minute_of(clean)[first])

    def edit(rows):
        rows[first][MAKER] = "False" if sold else "True"

    results = run(load(tmp_path, WHOLE, True, trades=edit))
    assert [results[n].status for n in NAMES] == ["pass", "fail", "fail", "pass"]
    assert spans(results["agg_values"]) == [(first, last)]
    side, other = ("sell", "buy") if sold else ("buy", "sell")
    assert details(results["agg_values"]) == [
        f"aggregated trade {500 + k}: side is taker {side} in aggTrades but taker "
        f"{other} on trade {1000 + first}"
    ]
    candle = clean.candles.iloc[m]
    qty = int(clean.trades["qty"][first])
    quote = int(clean.trades["quote"][first])
    sign = 1 if sold else -1
    assert spans(results["candle_values"]) == [minute_rows(clean, m)]
    assert details(results["candle_values"]) == [
        f"minute {clock(m)}: taker_volume is {number(candle['taker_volume'])} in "
        f"klines but {number(candle['taker_volume'] + sign * qty)} from the trades; "
        f"taker_quote is {number(candle['taker_quote'])} in klines but "
        f"{number(candle['taker_quote'] + sign * quote)} from the trades"
    ]


def test_time_of_one_trade(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)
    us = int(clean.trades["us"][first])

    def edit(rows):
        rows[last][TIME] = str(us + 1)

    result = run(load(tmp_path, WHOLE, True, trades=edit))["agg_values"]
    assert spans(result) == [(first, last)]
    before, after = (np.datetime64(t, "us") for t in (us, us + 1))
    assert details(result) == [
        f"aggregated trade {500 + k}: time is {before} UTC in aggTrades but "
        f"{after} UTC on trade {1000 + last}"
    ]


def test_each_candle_field_is_compared(tmp_path):
    names = ["open", "high", "low", "close", "volume", None, "quote_volume",
             "count", "taker_volume", "taker_quote"]
    clean = original(tmp_path, WHOLE, True)
    for column, name in enumerate(names, start=1):
        if name is None:
            continue  # close_time, which is not compared

        def edit(rows):
            step = "1" if name == "count" else "0.00000001"
            value = Decimal(rows[700][column]) + Decimal(step)
            rows[700][column] = str(value) if name == "count" else f"{value:.8f}"

        results = run(load(tmp_path / name, WHOLE, True, klines=edit))
        assert [results[n].status for n in NAMES] == ["pass", "pass", "fail", "pass"]
        assert spans(results["candle_values"]) == [minute_rows(clean, 700)]
        (detail,) = details(results["candle_values"])
        assert detail.startswith(f"minute {clock(700)}: {name} is ")


def test_deleted_trade(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)
    total = int(clean.aggs["qty"][k])
    qty = int(clean.trades["qty"][first + 1])

    def edit(rows):
        del rows[first + 1]

    results = run(load(tmp_path, WHOLE, True, trades=edit))
    assert [results[n].status for n in NAMES] == ["fail", "fail", "fail", "pass"]
    assert spans(results["agg_ids"]) == spans(results["agg_values"]) == [(first, last - 1)]
    size = last - first + 1
    assert details(results["agg_ids"]) == [
        f"aggregated trade {500 + k}: first_id {1000 + first} to last_id "
        f"{1000 + last} claims {size} trade ids, but the trades file has {size - 1} "
        "of them"
    ]
    assert details(results["agg_values"]) == [
        f"aggregated trade {500 + k}: quantity is {number(total)} in aggTrades but "
        f"the trades add up to {number(total - qty)}"
    ]
    assert "volume is " in details(results["candle_values"])[0]


@pytest.mark.parametrize("cut", ["start", "middle", "end"])
def test_removed_blocks_leave_one_span_each_side(tmp_path, cut):
    """Whole aggregated trades removed from the trades file only."""
    clean = original(tmp_path, WHOLE, True)
    k = {"start": 0, "middle": 1000, "end": len(clean.aggs) - 100}[cut]
    a, b = agg_rows(clean, k)[0], agg_rows(clean, k + 99)[1]

    def edit(rows):
        del rows[a : b + 1]

    results = run(load(tmp_path, WHOLE, True, trades=edit))
    hole = {"start": (0, 0), "middle": (a - 1, a), "end": (a - 1, a - 1)}[cut]
    ids = results["agg_ids"]
    assert ids.status == "fail"
    assert spans(ids) == [hole]
    f, last = clean.aggs["first_id"][k], clean.aggs["last_id"][k]
    assert details(ids) == [
        f"aggregated trade {500 + k}: first_id {f} to last_id {last} claims "
        f"{last - f + 1} trade ids, but the trades file has 0 of them (and 99 more "
        "aggregated trades here)"
    ]
    assert results["agg_values"].status == "pass"
    assert results["candle_values"].status == "fail"
    # The candles for the hole still count trades: neither absent nor empty.
    assert results["candle_minutes"].status == "pass"


def test_candles_counting_trades_that_are_not_there(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    a, b = minute_rows(clean, 700)[0], minute_rows(clean, 702)[1]

    def edit(rows):
        del rows[a : b + 1]

    result = run(load(tmp_path, WHOLE, True, trades=edit))["candle_values"]
    assert result.status == "fail"
    assert spans(result) == [(a - 1, a)]
    count = int(clean.candles["count"][700])
    (detail,) = details(result)
    assert detail.startswith(
        f"minute {clock(700)}: the trades file has no trade in this minute, but klines "
        "has volume "
    )
    assert f", count {count}, " in detail
    assert detail.endswith("(and 2 more minutes here)")


def drop_minutes(rows, start, stop, column, per_minute):
    rows[:] = [
        r for r in rows
        if not start <= (int(r[column]) * per_minute[0] - MIDNIGHT) // MINUTE < stop
    ]


def emptied(rows, m):
    for row in rows:
        if (int(row[OPEN_TIME]) - MIDNIGHT) // MINUTE == m:
            for column in (VOLUME, 7, 9, 10):
                row[column] = "0.00000000"
            row[COUNT] = "0"


def test_halt_is_listed(tmp_path):
    """80 minutes with neither trades nor candles, then one with an empty candle."""
    clean = original(tmp_path, WHOLE, True)
    a, b = minute_rows(clean, 600)[0], minute_rows(clean, 680)[1]

    def trades(rows):
        drop_minutes(rows, 600, 681, TIME, (1,))

    def aggs(rows):
        drop_minutes(rows, 600, 681, A_TIME, (1,))

    def klines(rows):
        drop_minutes(rows, 600, 680, OPEN_TIME, (1,))
        emptied(rows, 680)

    results = run(load(tmp_path, WHOLE, True, trades=trades, aggs=aggs, klines=klines))
    assert [results[n].status for n in NAMES] == ["pass", "pass", "pass", "listed"]
    result = results["candle_minutes"]
    assert spans(result) == [(a - 1, a)]
    assert details(result) == [
        f"no trades in 81 minutes from {clock(600)} to {clock(680)}: "
        "80 candles absent, 1 empty"
    ]
    assert result.note == quiet_note(80, 1, 0)


@pytest.mark.parametrize("column", [VOLUME, 7, 9, 10])
def test_an_empty_candle_has_no_volume(tmp_path, column):
    def trades(rows):
        drop_minutes(rows, 600, 601, TIME, (1,))

    def aggs(rows):
        drop_minutes(rows, 600, 601, A_TIME, (1,))

    def klines(rows):
        emptied(rows, 600)
        rows[600][column] = "0.00000001"

    day = load(tmp_path, WHOLE, True, trades=trades, aggs=aggs, klines=klines)
    results = run(day)
    assert results["candle_values"].status == "fail"
    (detail,) = details(results["candle_values"])
    assert detail.startswith(f"minute {clock(600)}: the trades file has no trade")
    assert detail.endswith(" 0.00000001")
    minutes = results["candle_minutes"]
    assert minutes.status == "pass"
    assert minutes.note == quiet_note(0, 0, 1)


def quiet_note(absent, empty, reporting):
    return (
        "Minutes of the day with no trades in the trades file: "
        f"{absent + empty + reporting} ({absent} with no candle, {empty} with an empty "
        f"candle, {reporting} with a candle that still reports trades or volume, which "
        "candle_values fails). A quiet or halted market is not a fault in the file, "
        "but a file cut short looks the same."
    )


def test_the_note_and_detail_count_every_minute_without_trades(tmp_path):
    """Trades cut from 600 to 699, whose candles stay; 640 and 650 have no candle."""
    clean = original(tmp_path, WHOLE, True)
    a, b = minute_rows(clean, 600)[0], minute_rows(clean, 699)[1]

    def trades(rows):
        drop_minutes(rows, 600, 700, TIME, (1,))

    def klines(rows):
        emptied(rows, 660)
        del rows[650], rows[640]

    result = run(load(tmp_path, WHOLE, True, trades=trades, klines=klines))[
        "candle_minutes"
    ]
    assert result.status == "listed"
    assert result.note == quiet_note(2, 1, 97)
    assert spans(result) == [(a - 1, a)]
    assert details(result) == [
        f"no trades in 100 minutes from {clock(600)} to {clock(699)}: 2 candles "
        "absent, 1 empty, 97 still reporting trades or volume"
    ]


def test_each_listed_hole_ends_where_it_ends(tmp_path):
    def trades(rows):
        drop_minutes(rows, 600, 603, TIME, (1,))
        drop_minutes(rows, 800, 802, TIME, (1,))

    def klines(rows):
        drop_minutes(rows, 800, 802, OPEN_TIME, (1,))
        drop_minutes(rows, 600, 603, OPEN_TIME, (1,))

    result = run(load(tmp_path, WHOLE, True, trades=trades, klines=klines))[
        "candle_minutes"
    ]
    assert details(result) == [
        f"no trades in 3 minutes from {clock(600)} to {clock(602)}: 3 candles absent, "
        "0 empty",
        f"no trades in 2 minutes from {clock(800)} to {clock(801)}: 2 candles absent, "
        "0 empty",
    ]


def test_a_negative_volume_in_a_quiet_minute_fails(tmp_path):
    def trades(rows):
        drop_minutes(rows, 600, 601, TIME, (1,))

    def klines(rows):
        emptied(rows, 600)
        rows[600][VOLUME] = "-0.00000001"

    results = run(load(tmp_path, WHOLE, True, trades=trades, klines=klines))
    assert results["candle_values"].status == "fail"
    assert details(results["candle_values"])[0].endswith("volume -0.00000001")


def test_both_wrong_candles_of_a_minute_are_described(tmp_path):
    def klines(rows):
        rows.insert(700, list(rows[700]))
        rows[700][HIGH] = "900.00000000"
        rows[701][HIGH] = "901.00000000"

    result = run(load(tmp_path, WHOLE, True, klines=klines))["candle_values"]
    (detail,) = details(result)
    assert "high is 900 in klines" in detail and "high is 901 in klines" in detail


def test_missing_candle_with_trades_fails(tmp_path):
    clean = original(tmp_path, WHOLE, True)

    def klines(rows):
        del rows[700]

    results = run(load(tmp_path, WHOLE, True, klines=klines))
    assert [results[n].status for n in NAMES] == ["pass", "pass", "pass", "fail"]
    result = results["candle_minutes"]
    a, b = minute_rows(clean, 700)
    assert spans(result) == [(a, b)]
    assert details(result) == [f"minute {clock(700)}: {b - a + 1} trades and no candle"]
    assert result.note == ""


def test_a_fail_names_only_failures_and_still_counts_quiet_minutes(tmp_path):
    day = load(tmp_path, klines=lambda rows: rows.__delitem__(3))
    result = run(day)["candle_minutes"]
    assert result.status == "fail"
    assert spans(result) == [minute_rows(day, 3)]
    assert result.note.startswith("Minutes of the day with no trades in the trades file: ")


def test_two_candles_for_a_minute_fail(tmp_path):
    clean = original(tmp_path, WHOLE, True)

    def klines(rows):
        rows.insert(700, list(rows[700]))

    results = run(load(tmp_path, WHOLE, True, klines=klines))
    assert [results[n].status for n in NAMES] == ["pass", "pass", "pass", "fail"]
    assert spans(results["candle_minutes"]) == [minute_rows(clean, 700)]
    assert details(results["candle_minutes"]) == [f"minute {clock(700)}: 2 candles"]


@pytest.mark.parametrize("m, row", [(-1, 0), (1440, -1)])
def test_a_candle_outside_the_day_fails(tmp_path, m, row):
    def klines(rows):
        extra = list(rows[0])
        extra[OPEN_TIME] = str(MIDNIGHT + m * MINUTE)
        rows.append(extra)
        emptied(rows, m)

    day = load(tmp_path, WHOLE, True, klines=klines)
    result = run(day)["candle_minutes"]
    row %= len(day.trades)
    assert result.status == "fail"
    assert spans(result) == [(row, row)]
    assert details(result) == [f"minute {clock(m)}: a candle outside {DAY}"]


def test_a_trade_moved_out_of_the_day(tmp_path):
    def trades(rows):
        rows[100][TIME] = str(int(rows[100][TIME]) // 1000)

    day = load(tmp_path, WHOLE, True, trades=trades)
    result = run(day)["candle_minutes"]
    assert result.status == "fail"
    assert spans(result) == [(100, 100)]
    assert details(result)[0].endswith(": 1 trade and no candle")


def test_scattered_rows_of_a_minute_do_not_drag_in_the_rows_between(tmp_path):
    clean = original(tmp_path, WHOLE, True)
    target = int(clean.trades["us"][3000])
    m = int(minute_of(clean)[3000])

    def trades(rows):
        rows[100][TIME] = str(target)

    day = load(tmp_path, WHOLE, True, trades=trades)
    result = run(day)["candle_values"]
    a, b = minute_rows(clean, int(minute_of(clean)[100]))
    assert a < 100 < b
    assert spans(result) == [(a, 99), (100, 100), (101, b), minute_rows(clean, m)]


def test_a_span_stops_where_the_rows_of_its_minute_stop(tmp_path):
    """One row of minute 700 moved far up the file, its time untouched."""
    clean = original(tmp_path, WHOLE, True)
    a, b = minute_rows(clean, 700)

    def trades(rows):
        rows.insert(100, rows.pop(a))

    def klines(rows):
        del rows[700]

    day = load(tmp_path, WHOLE, True, trades=trades, klines=klines)
    result = run(day)["candle_minutes"]
    assert spans(result) == [(100, 100), (a + 1, b)]
    assert len(set(details(result))) == 1


def test_a_long_range_over_shorter_ones_keeps_its_rows(tmp_path):
    """Aggregated trade 40 stretched over 41 and 42, and 42 removed."""
    clean = original(tmp_path)
    first, last = agg_rows(clean, 40)
    third = agg_rows(clean, 42)

    def aggs(rows):
        rows[40][LAST] = rows[42][LAST]
        del rows[42]

    result = run(load(tmp_path, aggs=aggs))["agg_values"]
    assert spans(result) == [(first, third[1])]
    assert all(d.startswith("aggregated trade 540: ") for d in details(result))


def test_a_long_range_keeps_its_rows_when_one_inside_it_fails_too(tmp_path):
    """As above, with a wrong price on 41, which lies inside the stretched 40."""
    clean = original(tmp_path)
    first, last = agg_rows(clean, 40)
    second, third = agg_rows(clean, 41), agg_rows(clean, 42)

    def aggs(rows):
        rows[40][LAST] = rows[42][LAST]
        rows[41][A_PRICE] = plus(rows[41][A_PRICE], "1")
        del rows[42]

    result = run(load(tmp_path, aggs=aggs))["agg_values"]
    assert spans(result) == [(first, last), second, third]
    assert [d.split(":")[0] for d in details(result)] == [
        f"aggregated trade {agg}" for agg in (540, 541, 540)
    ]


def test_two_wrong_copies_are_both_named(tmp_path):
    """Only one can own the rows; the other is shown by its first and last trade."""
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def aggs(rows):
        copy = list(rows[k])
        rows[k][A_QTY] = plus(rows[k][A_QTY], "1")
        copy[A_QTY] = plus(copy[A_QTY], "2")
        rows.insert(k + 1, copy)

    result = run(load(tmp_path, aggs=aggs))["agg_values"]
    assert spans(result) == [(first, first), (first, last), (last, last)]
    assert len(set(details(result))) == 2


def test_one_quiet_minute_with_an_empty_candle_is_listed(tmp_path):
    def trades(rows):
        drop_minutes(rows, 600, 601, TIME, (1,))

    results = run(load(tmp_path, WHOLE, True, trades=trades,
                       klines=lambda rows: emptied(rows, 600)))
    result = results["candle_minutes"]
    assert result.status == "listed"
    assert details(result) == [
        f"no trades in minute {clock(600)}: 0 candles absent, 1 empty"
    ]


def following(more):
    if not more:
        return ""
    return f" (and {more} more {'id' if more == 1 else 'ids'} in the rows after it)"


def test_a_missing_aggregated_trade_leaves_its_trades_uncovered(tmp_path):
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def aggs(rows):
        del rows[k]

    results = run(load(tmp_path, aggs=aggs))
    assert results["agg_ids"].status == "fail"
    assert spans(results["agg_ids"]) == [(first, last)]
    assert details(results["agg_ids"]) == [
        f"trade id {1000 + first} is covered by no aggregated trade"
        + following(last - first)
    ]
    assert results["agg_values"].status == "pass"


def test_overlapping_aggregated_trades_fail(tmp_path):
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def aggs(rows):
        rows[k - 1][LAST] = str(1000 + first)

    result = run(load(tmp_path, aggs=aggs))["agg_ids"]
    assert spans(result) == [(first, first)]
    assert details(result) == [f"trade id {1000 + first} is in 2 aggregated trades"]


def test_an_aggregated_trade_given_twice_fails(tmp_path):
    clean = original(tmp_path)
    first, last = agg_rows(clean, 40)

    def aggs(rows):
        rows.insert(40, list(rows[40]))

    results = run(load(tmp_path, aggs=aggs))
    assert spans(results["agg_ids"]) == [(first, last)]
    assert details(results["agg_ids"]) == [
        f"trade id {1000 + first} is in 2 aggregated trades" + following(last - first)
    ]
    assert results["agg_values"].status == "pass"


@pytest.mark.parametrize("copy_first", [True, False])
def test_a_wrong_second_copy_is_named_whichever_comes_first(tmp_path, copy_first):
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def aggs(rows):
        copy = list(rows[k])
        copy[A_QTY] = plus(copy[A_QTY], "1")
        rows.insert(k if copy_first else k + 1, copy)

    result = run(load(tmp_path, aggs=aggs))["agg_values"]
    assert result.status == "fail"
    assert spans(result) == [(first, last)]
    assert all("quantity is" in d for d in details(result))


def test_a_repeated_trade_fails(tmp_path):
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def trades(rows):
        rows.insert(first + 1, list(rows[first]))

    results = run(load(tmp_path, trades=trades))
    assert spans(results["agg_ids"]) == [(first, first + 1)]
    assert details(results["agg_ids"]) == [
        f"trade id {1000 + first} appears 2 times in the trades file"
    ]
    assert spans(results["agg_values"]) == [(first, last + 1)]


def test_last_id_below_first_id_fails(tmp_path):
    def aggs(rows):
        rows[40][FIRST], rows[40][LAST] = "900000", "1"

    clean = original(tmp_path)
    first, last = agg_rows(clean, 40)
    result = run(load(tmp_path, aggs=aggs))["agg_ids"]
    # Its trades, now covered by nothing, and the hole where first_id would be.
    assert spans(result) == [(first, last), (599, 599)]
    assert details(result)[1] == "aggregated trade 540: last_id 1 is below first_id 900000"

    def beyond(rows):
        rows[-1][FIRST], rows[-1][LAST] = "900000", "1"

    clean = load(tmp_path / "beyond", aggs=beyond)
    result = run(clean)["agg_ids"]
    k = len(clean.aggs) - 1
    assert "last_id 1 is below first_id 900000" in " ".join(details(result))
    assert clean.aggs["agg_id"][k] == 500 + k


@pytest.mark.parametrize("first_id, row", [(900000, -1), (-5, 0), (1300, None)])
def test_a_backwards_range_alone_still_has_a_span(tmp_path, first_id, row):
    def aggs(rows):
        extra = list(rows[0])
        extra[0], extra[FIRST], extra[LAST] = "7", str(first_id), "-9"
        rows.append(extra)

    results = run(load(tmp_path, aggs=aggs))
    result = results["agg_ids"]
    assert result.status == "fail"
    wanted = {-1: (599, 599), 0: (0, 0), None: (299, 300)}[row]
    assert spans(result) == [wanted]
    assert details(result) == [
        f"aggregated trade 7: last_id -9 is below first_id {first_id}"
    ]
    assert results["agg_values"].status == "pass"


@pytest.mark.parametrize("column, value", [(LAST, 2**63 - 1), (FIRST, -(2**63))])
def test_a_wildly_damaged_range_fails_without_expanding_it(tmp_path, column, value):
    def aggs(rows):
        rows[40][column] = str(value)

    day = load(tmp_path, aggs=aggs)
    results = run(day)
    assert results["agg_ids"].status == "fail"
    assert results["agg_values"].status == "fail"
    assert any("aggregated trade 540" in d for d in details(results["agg_ids"]))
    assert any("aggregated trade 540" in d for d in details(results["agg_values"]))


def test_one_absurd_last_id_gives_one_span(tmp_path):
    clean = original(tmp_path)
    first, last = agg_rows(clean, 40)

    def aggs(rows):
        rows[40][LAST] = str(2**62)

    result = run(load(tmp_path, aggs=aggs))["agg_ids"]
    assert spans(result) == [(first, 599)]
    assert details(result) == [
        f"aggregated trade 540: first_id {1000 + first} to last_id {2**62} claims "
        f"{2**62 - 999 - first} trade ids, but the trades file has {600 - first} of "
        f"them; {599 - last} of its rows are claimed by other aggregated trades too"
    ]


def test_a_repeat_inside_a_short_aggregated_trade_is_said_too(tmp_path):
    clean = original(tmp_path)
    k = long_agg(clean)
    first, last = agg_rows(clean, k)

    def trades(rows):
        rows[first + 1] = list(rows[first])

    result = run(load(tmp_path, trades=trades))["agg_ids"]
    size = last - first + 1
    assert spans(result) == [(first, last)]
    assert details(result) == [
        f"aggregated trade {500 + k}: first_id {1000 + first} to last_id "
        f"{1000 + last} claims {size} trade ids, but the trades file has {size - 1} "
        "of them; 1 of its rows repeats an id"
    ]


def test_each_kind_of_trouble_gets_its_own_words(tmp_path):
    """Aggregated trade 39 stretched over one trade of 40, and 41 and 42 removed."""
    clean = original(tmp_path)
    over = agg_rows(clean, 40)[0]
    a, b = agg_rows(clean, 41)[0], agg_rows(clean, 42)[1]

    def aggs(rows):
        rows[39][LAST] = str(1000 + over)
        del rows[41:43]

    result = run(load(tmp_path, aggs=aggs))["agg_ids"]
    assert spans(result) == [(over, over), (a, b)]
    assert details(result) == [
        f"trade id {1000 + over} is in 2 aggregated trades",
        f"trade id {1000 + a} is covered by no aggregated trade" + following(b - a),
    ]


def test_spans_come_in_file_order(tmp_path):
    clean = original(tmp_path)
    uncovered = agg_rows(clean, 40)

    def aggs(rows):
        del rows[40]
        rows.append(["7", rows[0][A_PRICE], rows[0][A_QTY], "-5", "-9",
                     *rows[0][A_TIME:]])

    result = run(load(tmp_path, aggs=aggs))["agg_ids"]
    assert spans(result) == [(0, 0), uncovered]


def test_sums_that_cancel_overall_are_still_exact():
    big = 2**62
    values = np.array([big, big, big, -big, -big, -big], np.int64)
    total = crossfile._sums(values, np.array([0, 1]), np.array([3, 6]))
    assert [int(t) for t in total] == [3 * big, -big]


@pytest.mark.parametrize("big", [2**62, 2**63 - 1])
def test_sums_stay_exact_beyond_int64(big):
    """Ranges whose running total leaves int64, though their own sums may not."""
    values = np.array([big, big, -big, 7, big], np.int64)
    lo, hi = np.array([0, 0, 1, 3]), np.array([2, 5, 4, 4])
    assert [int(t) for t in crossfile._sums(values, lo, hi)] == [
        2 * big, 2 * big + 7, 7, 7
    ]


def test_ordinary_sums_are_int64():
    values = np.full(1000, 10**8 * 10**6, np.int64)  # far past largest * rows
    total = crossfile._sums(values, np.array([0]), np.array([10]))
    assert total.dtype == np.int64 and total.tolist() == [10**15]


@pytest.mark.parametrize("big", [20_000])
def test_every_range_too_wide_does_not_take_the_square_of_the_rows(big):
    ids = np.arange(big)
    ones = np.ones(big, np.int64)
    trades = pd.DataFrame(
        {"id": ids, "price": ones, "qty": ones, "us": ones, "maker": ones == 0}
    )
    aggs = pd.DataFrame(
        {"agg_id": ids, "price": ones, "qty": ones, "first_id": ids,
         "last_id": np.full(big, 2**62), "us": ones, "maker": ones == 0}
    )
    start = time.perf_counter()
    result = crossfile.CROSS["agg_values"](days.PairDay(PAIR, DAY, trades, aggs, None))
    assert time.perf_counter() - start < 2  # about 0.1 s; adding each range up: 4 s
    assert result.status == "fail"
    assert len(result.spans) == big - 1  # the last range holds one trade, and matches


def test_row_order_is_not_assumed(tmp_path):
    day = load(tmp_path, trades=lambda rows: rows.reverse(),
               aggs=lambda rows: rows.reverse())
    results = run(day)
    assert results["agg_ids"].status == results["agg_values"].status == "pass"
    # A candle's open and close are the first and last trade as the file has them.
    assert results["candle_values"].status == "fail"
    assert results["candle_minutes"].status == "listed"
    ((row, _),) = spans(results["candle_minutes"])
    assert minute_of(day)[row] == minute_of(day).max()


def test_a_quantity_sum_that_wraps_round_is_not_a_match():
    top = 2**63 - 1
    trades = pd.DataFrame(
        {"id": np.arange(3), "price": np.ones(3, np.int64),
         "qty": np.array([top, top, 7], np.int64), "quote": np.ones(3, np.int64),
         "us": np.full(3, MIDNIGHT), "maker": np.zeros(3, bool)}
    )
    # top + top + 7 is 2**64 + 5, which int64 reads as 5.
    aggs = pd.DataFrame(
        {"agg_id": [9], "price": [1], "qty": [5], "first_id": [0], "last_id": [2],
         "us": [MIDNIGHT], "maker": [False]}
    )
    candles = pd.DataFrame(
        {"minute": [MIDNIGHT // MINUTE], "open": [1], "high": [1], "low": [1],
         "close": [1], "volume": [5], "quote_volume": [3], "count": [3],
         "taker_volume": [5], "taker_quote": [3]}
    )
    day = days.PairDay(PAIR, DAY, trades, aggs, candles)
    result = crossfile.CROSS["agg_values"](day)
    assert result.status == "fail"
    assert details(result) == [
        "aggregated trade 9: quantity is 0.00000005 in aggTrades but the trades add "
        "up to 184467440737.09551621"
    ]
    assert details(crossfile.CROSS["candle_values"](day))[0].count(
        "184467440737.09551621"
    ) == 2


def beside(keys, key):
    """For a key that no row has, the rows on either side of where it would be."""
    out = set()
    below = [k for k in keys if k < key]
    above = [k for k in keys if k > key]
    if below:
        nearest = max(below)
        out.add(max(i for i, k in enumerate(keys) if k == nearest))
    if above:
        nearest = min(above)
        out.add(keys.index(nearest))
    return out


def by_hand(day):
    """Status and covered rows of the four rules, worked out one row at a time."""
    trades = day.trades.to_dict("records")
    aggs = day.aggs.to_dict("records")
    ids = [t["id"] for t in trades]
    every = range(len(trades))

    claims = [
        [i for i in every if a["first_id"] <= ids[i] <= a["last_id"]] for a in aggs
    ]
    ids_rows = {
        i for i in every
        if sum(a["first_id"] <= ids[i] <= a["last_id"] for a in aggs) != 1
        or ids.count(ids[i]) != 1
    }
    values_rows = set()
    for a, rows in zip(aggs, claims):
        present = {ids[i] for i in rows}
        if (a["last_id"] < a["first_id"]
                or len(present) != a["last_id"] - a["first_id"] + 1):
            # Half an id stands for the place where first_id would be.
            ids_rows |= set(rows) or beside(ids, a["first_id"] - Fraction(1, 2))
        if rows and (
            any(
                (trades[i]["price"], trades[i]["maker"], trades[i]["us"])
                != (a["price"], a["maker"], a["us"])
                for i in rows
            )
            or sum(trades[i]["qty"] for i in rows) != a["qty"]
        ):
            values_rows |= set(rows)

    stamp = [t["us"] // MINUTE for t in trades]
    minutes = {}
    for i, m in enumerate(stamp):
        minutes.setdefault(m, []).append(i)

    def rows_of_minute(m):
        return set(minutes[m]) if m in minutes else beside(stamp, m)

    candle_rows, reporting = set(), set()
    candles = day.candles.to_dict("records")
    for c in candles:
        inside = [trades[i] for i in minutes.get(c["minute"], [])]
        bought = [t for t in inside if not t["maker"]]
        built = {
            "volume": sum(t["qty"] for t in inside),
            "quote_volume": sum(t["quote"] for t in inside),
            "count": len(inside),
            "taker_volume": sum(t["qty"] for t in bought),
            "taker_quote": sum(t["quote"] for t in bought),
        }
        if any(c[name] for name in built):
            reporting.add(c["minute"])
        if inside:
            prices = [t["price"] for t in inside]
            built |= {"open": prices[0], "high": max(prices), "low": min(prices),
                      "close": prices[-1]}
        if any(c[name] != value for name, value in built.items()):
            candle_rows |= rows_of_minute(c["minute"])

    stamps = [c["minute"] for c in candles]
    first = MIDNIGHT // MINUTE
    whole = range(first, first + 1440)
    wrong = (
        (set(minutes) - set(stamps))
        | {m for m in stamps if stamps.count(m) > 1}
        | {m for m in stamps if m not in whole}
    )
    quiet = set(whole) - set(minutes)
    listed = {m for m in quiet if m not in reporting}
    # Quiet minutes with as many traded minutes before them share one hole.
    traded = sorted(minutes)
    named = wrong or {bisect(traded, m): m for m in listed}.values()
    minute_rows_, minute_status = set(), "pass"
    for m in named:
        minute_rows_ |= rows_of_minute(m)
        minute_status = "fail" if wrong else "listed"

    def judged(rows):
        return ("fail" if rows else "pass"), rows

    return {
        "agg_ids": judged(ids_rows),
        "agg_values": judged(values_rows),
        "candle_values": judged(candle_rows),
        "candle_minutes": (minute_status, minute_rows_),
    }, len(quiet)


def covered(result):
    return {row for a, b in spans(result) for row in range(a, b + 1)}


def damage(day, rng):
    """A copy of the day with a few random things wrong with it."""
    tables = {name: getattr(day, name).copy() for name in ("trades", "aggs", "candles")}
    for _ in range(int(rng.integers(1, 5))):
        name = str(rng.choice(list(tables)))
        table = tables[name]
        i, j = (int(x) for x in rng.integers(0, len(table), 2))
        kind = int(rng.integers(0, 7))
        if kind == 6 and name == "aggs":  # stretch ranges over their neighbours
            last = table["last_id"].to_numpy().copy()
            wide = int(rng.choice([1, 5, 40, 2**62]))
            last[i : i + int(rng.choice([1, 1, 3, 20]))] += wide
            table = table.assign(last_id=last)
        elif kind == 0:  # remove a block
            table = table.drop(table.index[i : i + int(rng.integers(1, 40))])
        elif kind == 1:  # repeat a row
            table = pd.concat([table.iloc[: j + 1], table.iloc[[i]], table.iloc[j + 1 :]])
        elif kind == 2:  # swap two rows
            order = np.arange(len(table))
            order[[i, j]] = order[[j, i]]
            table = table.iloc[order]
        else:  # copy, nudge or blow up one value
            column = str(rng.choice(table.columns))
            values = table[column].to_numpy().copy()
            if values.dtype == bool:
                values[i] = ~values[i]
            elif kind == 3:
                values[i] = values[j]
            elif kind == 4:
                values[i] += int(rng.choice([-1, 1]))
            else:
                big = [0, -(10**9), 10**15, 3 * MINUTE, -86_400_000_000]
                values[i] += int(rng.choice(big))
            table = table.assign(**{column: values})
        if len(table):
            tables[name] = table.reset_index(drop=True)
    return days.PairDay(PAIR, DAY, **tables)


def test_damage_of_any_kind_is_judged_and_located(tmp_path):
    clean = original(tmp_path, 120)
    rng = np.random.default_rng(0)
    seen = {name: set() for name in NAMES}
    for trial in range(500):
        day = damage(clean, rng)
        results = run(day)
        wanted, quiet = by_hand(day)
        for name, result in results.items():
            seen[name].add(result.status)
            assert (result.status, covered(result)) == wanted[name], (trial, name)
            for first, last in spans(result):
                assert 0 <= first <= last < len(day.trades), (trial, name)
            assert all(details(result))
            ordered = spans(result)
            assert ordered == sorted(ordered), (trial, name)
        note = results["candle_minutes"].note
        assert f"in the trades file: {quiet} (" in note, trial
    assert seen["agg_ids"] == seen["agg_values"] == seen["candle_values"] == {"pass", "fail"}
    assert seen["candle_minutes"] == {"listed", "fail"}


def test_one_absent_candle_is_one_candle(tmp_path):
    def trades(rows):
        drop_minutes(rows, 600, 601, TIME, (1,))

    def klines(rows):
        drop_minutes(rows, 600, 601, OPEN_TIME, (1,))

    result = run(load(tmp_path, WHOLE, True, trades=trades, klines=klines))[
        "candle_minutes"
    ]
    assert details(result) == [
        f"no trades in minute {clock(600)}: 1 candle absent, 0 empty"
    ]
