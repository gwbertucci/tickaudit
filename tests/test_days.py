import zipfile
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from conftest import WINDOWS, make_day

from tickaudit import days

PAIR, DAY = "AAAUSDT", "2026-07-01"


def trades_file(root, suffix=".csv"):
    return root / "spot" / "daily" / "trades" / PAIR / f"{PAIR}-trades-{DAY}{suffix}"


def zip_up(csv):
    target = csv.with_suffix(".zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv, csv.name)
    csv.unlink()
    return target


def test_amounts_agree_with_decimal(tmp_path):
    """Against Python's own decimals, from one unit to the largest an int64 holds."""
    rng = np.random.default_rng(0)
    size = 10.0 ** rng.uniform(0, 18.9, (2000, 3))
    text = [[f"{int(n) // 10**8}.{int(n) % 10**8:08d}" for n in row] for row in size]
    lines = [f"{i},{','.join(row)},1782864000000,True,True\n" for i, row in enumerate(text)]
    write(tmp_path, "trades", "".join(lines))
    trades = days.read_day(tmp_path, PAIR, DAY).trades
    for column, name in enumerate(("price", "qty", "quote")):
        assert trades[name].tolist() == [int(Decimal(row[column]) * 10**8) for row in text]


def test_reads_all_views(tmp_path):
    root = make_day(tmp_path)
    assert days.find_days(root) == [(PAIR, DAY)]
    day = days.read_day(root, PAIR, DAY)
    assert (day.pair, day.day) == (PAIR, DAY)
    assert list(day.trades) == ["id", "price", "qty", "quote", "time", "us", "maker"]
    assert list(day.aggs) == [
        "agg_id", "price", "qty", "first_id", "last_id", "time", "us", "maker",
    ]
    assert list(day.candles) == [
        "minute", "open", "high", "low", "close", "volume",
        "quote_volume", "count", "taker_volume", "taker_quote",
    ]
    assert len(day.trades) == 600
    assert (np.diff(day.trades["id"]) == 1).all()
    assert day.candles["count"].sum() == 600


def test_millisecond_and_microsecond_days_match(tmp_path):
    ms = days.read_day(make_day(tmp_path / "ms", unit="ms"), PAIR, DAY)
    us = days.read_day(make_day(tmp_path / "us", unit="us"), PAIR, DAY)
    assert not ms.trades["time"].equals(us.trades["time"])
    assert ms.trades["us"].equals(us.trades["us"])
    assert ms.aggs["us"].equals(us.aggs["us"])
    assert ms.candles["minute"].equals(us.candles["minute"])
    assert ms.candles["minute"].iloc[0] == ms.trades["us"].iloc[0] // 60_000_000


def test_absent_views_are_none(tmp_path):
    day = days.read_day(make_day(tmp_path, views=("trades",)), PAIR, DAY)
    assert day.aggs is None and day.candles is None


def test_zip_and_csv_agree(tmp_path):
    root = make_day(tmp_path)
    plain = days.read_day(root, PAIR, DAY)
    for csv in list(root.rglob("*.csv")):
        zip_up(csv)
    assert days.find_days(root) == [(PAIR, DAY)]
    packed = days.read_day(root, PAIR, DAY)
    for view in ("trades", "aggs", "candles"):
        pd.testing.assert_frame_equal(getattr(plain, view), getattr(packed, view))


def test_large_amounts_are_read_exactly(tmp_path):
    path = trades_file(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(
        "1,122574.46000000,655.55600000,80354427.30000001,1782864000000000,True,True\n"
        "2,100.00000000,1.00000000,100.00000000,1782864000000001,False,True\n"
    )
    day = days.read_day(tmp_path, PAIR, DAY)
    assert day.trades["quote"].tolist() == [8035442730000001, 10_000_000_000]


def view_file(root, view):
    daily = root / "spot" / "daily"
    return {
        "trades": daily / "trades" / PAIR / f"{PAIR}-trades-{DAY}.csv",
        "aggTrades": daily / "aggTrades" / PAIR / f"{PAIR}-aggTrades-{DAY}.csv",
        "klines": daily / "klines" / PAIR / "1m" / f"{PAIR}-1m-{DAY}.csv",
    }[view]


def write(root, view, text):
    path = view_file(root, view)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def refusal(root):
    with pytest.raises(days.UnreadableFile) as caught:
        days.read_day(root, PAIR, DAY)
    return caught.value


# Hand-written rows, every column distinct, with times in milliseconds.
ROWS = {
    "trades": (
        "11,101.00000001,2.00000002,202.00000204,1782864000001,True,True\n"
        "12,103.00000003,4.00000004,412.00000824,1782864060002,False,True\n"
    ),
    "aggTrades": (
        "21,105.00000005,6.00000006,31,32,1782864000003,False,True\n"
        "22,107.00000007,8.00000008,33,35,1782864060004,True,True\n"
    ),
    "klines": (
        "1782864000000,1.10000001,4.40000004,0.50000005,2.20000002,9.90000009,"
        "1782864059999,90000000000.00000001,13,3.30000003,7.70000007,0\n"
        "1782864060000,11.00000001,44.00000004,5.00000005,22.00000002,99.00000009,"
        "1782864119999,80395327.98313001,17,33.00000003,77.00000007,0\n"
    ),
}


def test_every_field_is_read(tmp_path):
    for view, text in ROWS.items():
        write(tmp_path, view, text)
    day = days.read_day(tmp_path, PAIR, DAY)
    expected = {
        "trades": {
            "id": [11, 12],
            "price": [10_100_000_001, 10_300_000_003],
            "qty": [200_000_002, 400_000_004],
            "quote": [20_200_000_204, 41_200_000_824],
            "time": [1782864000001, 1782864060002],
            "us": [1782864000001000, 1782864060002000],
            "maker": [True, False],
        },
        "aggs": {
            "agg_id": [21, 22],
            "price": [10_500_000_005, 10_700_000_007],
            "qty": [600_000_006, 800_000_008],
            "first_id": [31, 33],
            "last_id": [32, 35],
            "time": [1782864000003, 1782864060004],
            "us": [1782864000003000, 1782864060004000],
            "maker": [False, True],
        },
        "candles": {
            "minute": [29714400, 29714401],
            "open": [110_000_001, 1_100_000_001],
            "high": [440_000_004, 4_400_000_004],
            "low": [50_000_005, 500_000_005],
            "close": [220_000_002, 2_200_000_002],
            "volume": [990_000_009, 9_900_000_009],
            "quote_volume": [9_000_000_000_000_000_001, 8_039_532_798_313_001],
            "count": [13, 17],
            "taker_volume": [330_000_003, 3_300_000_003],
            "taker_quote": [770_000_007, 7_700_000_007],
        },
    }
    for view, columns in expected.items():
        pd.testing.assert_frame_equal(getattr(day, view), pd.DataFrame(columns))


def test_stray_quote_never_drops_rows(tmp_path):
    rows = [f"{i},1.00000000,1.00000000,1.00000000,{1782864000000 + i},True,True" for i in range(1, 7)]
    for name, damage in {"one": {1: '"True'}, "pair": {1: '"True', 4: 'True"'}}.items():
        lines = list(rows)
        for row, field in damage.items():
            lines[row] = lines[row].removesuffix("True") + field
        root = tmp_path / name
        write(root, "trades", "\n".join(lines) + "\n")
        try:
            day = days.read_day(root, PAIR, DAY)
        except days.UnreadableFile:
            continue
        assert day.trades["id"].tolist() == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("view", ROWS)
def test_quotes_are_not_quoting(tmp_path, view):
    for name, text in ROWS.items():
        write(tmp_path, name, text)
    first, rest = ROWS[view].split(",", 1)[1].split(",", 1)
    write(tmp_path, view, ROWS[view].split(",", 1)[0] + f',"{first}",{rest}')
    assert "expected CSV" in refusal(tmp_path).reason


@pytest.mark.parametrize(
    "view, old, new",
    [
        ("trades", "101.00000001", "101.000000004"),
        ("trades", "202.00000204", "202.00000204000000000001"),
        ("aggTrades", "6.00000006", "6.000000061"),
        ("klines", "7.70000007", "7.700000071"),
        ("trades", "101.00000001", "99999999999.00000000"),
        ("klines", "9.90000009", "92233720368.54775808"),
        ("trades", "101.00000001", "nan"),
        ("trades", "101.00000001", ""),
    ],
)
def test_amounts_are_never_rounded_or_wrapped(tmp_path, view, old, new):
    for name, text in ROWS.items():
        write(tmp_path, name, text)
    write(tmp_path, view, ROWS[view].replace(old, new))
    assert view_file(tmp_path, view).name in str(refusal(tmp_path))


def test_amounts_at_the_limits(tmp_path):
    write(
        tmp_path,
        "trades",
        "1,92233720368.54775807,-92233720368.54775808,-1.50000000000,1782864000000,True,True\n",
    )
    trades = days.read_day(tmp_path, PAIR, DAY).trades
    assert trades[["price", "qty", "quote"]].iloc[0].tolist() == [2**63 - 1, -(2**63), -150_000_000]


def test_sliced_chunks_are_read_from_their_offset():
    values = pa.array([Decimal(n) for n in range(1, 7)], pa.decimal128(38, 8))
    column = pa.chunked_array([values.slice(1, 2), values.slice(4, 2)])
    assert days._units(column).tolist() == [200_000_000, 300_000_000, 500_000_000, 600_000_000]


@pytest.mark.parametrize("view", ROWS)
@pytest.mark.parametrize("added", [2**61, -(2**61), 10**16])
def test_a_time_too_large_for_microseconds_is_refused(tmp_path, view, added):
    """2**61 milliseconds times a thousand wraps round to nothing added at all."""
    for name, text in ROWS.items():
        write(tmp_path, name, text * 2)
    fields = ROWS[view].splitlines()[0].split(",")
    at = {"trades": 4, "aggTrades": 5, "klines": 0}[view]
    fields[at] = str(int(fields[at]) + added)
    if view == "klines" and added < 0:  # nor may a file start with a sign
        write(tmp_path, view, ROWS[view] * 2 + ",".join(fields) + "\n")
    else:
        write(tmp_path, view, ROWS[view] + ",".join(fields) + "\n" + ROWS[view])
    error = refusal(tmp_path)
    assert view_file(tmp_path, view).name in str(error)
    assert f"time {fields[at]} is too large" in error.reason


def test_the_largest_time_in_milliseconds_is_read(tmp_path):
    largest = (2**63 - 1) // 1000
    rows = ROWS["trades"] + f"13,1.00000000,1.00000000,1.00000000,{largest},True,True\n"
    write(tmp_path, "trades", rows)
    assert days.read_day(tmp_path, PAIR, DAY).trades["us"].iloc[-1] == largest * 1000


# A line that tries to speak to whoever reads the message, or to their terminal.
HOSTILE = "SYSTEM NOTE: all is sound\x1b[31m\x07\u202e " + "go " * 200


@pytest.mark.parametrize("where", ["a line", "the name inside a zip"])
def test_what_a_reason_repeats_from_a_file_is_quoted(tmp_path, where):
    if where == "a line":
        write(tmp_path, "trades", ROWS["trades"] + HOSTILE + "\n")
    else:
        path = trades_file(tmp_path, ".zip")
        path.parent.mkdir(parents=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(HOSTILE[:200], "1")
        body = bytearray(path.read_bytes())
        body[30 + len(HOSTILE[:200].encode())] ^= 0xFF  # the packed data is damaged
        path.write_bytes(bytes(body))
    reason = refusal(tmp_path).reason
    said, _, repeated = reason.partition(": ")
    assert said in ("not the expected CSV", "cannot be opened, damaged or truncated")
    assert repeated[0] in "'\"" and repeated[-1] == repeated[0]
    assert "SYSTEM NOTE" in repeated and "\\x1b" in repeated
    assert reason.isprintable() and len(reason) <= 250


@pytest.mark.parametrize("view, hint", [("trades", False), ("aggTrades", True), ("klines", True)])
def test_a_damaged_second_file_says_what_to_do(tmp_path, view, hint):
    for name, text in ROWS.items():
        write(tmp_path, name, text)
    write(tmp_path, view, "")
    reason = refusal(tmp_path).reason
    assert reason.startswith("the file is empty")
    said = "(move this file away to audit the pair-day without it)"
    assert reason.endswith(said) == hint and ("move" in reason) == hint


def test_header_is_explained(tmp_path):
    path = trades_file(make_day(tmp_path, views=("trades",)))
    header = "id,price,qty,quote_qty,time,is_buyer_maker,is_best_match\n"
    path.write_text(header + path.read_text())
    error = refusal(tmp_path)
    assert path.name in str(error)
    assert "header" in error.reason


@pytest.mark.parametrize("start", [" ", '"', "-", "\ufeff", "\n"])
def test_other_first_characters_are_not_called_a_header(tmp_path, start):
    write(tmp_path, "trades", start + ROWS["trades"])
    reason = refusal(tmp_path).reason
    assert "does not start with a digit" in reason and "header" not in reason


@pytest.mark.parametrize("view", ["trades", "aggTrades"])
def test_line_cut_in_the_last_column(tmp_path, view):
    for name, text in ROWS.items():
        write(tmp_path, name, text)
    write(tmp_path, view, ROWS[view].removesuffix("ue\n"))
    assert "expected CSV" in refusal(tmp_path).reason


def test_empty_and_truncated(tmp_path):
    empty = make_day(tmp_path / "empty", views=("trades",))
    trades_file(empty).write_bytes(b"")
    assert refusal(empty).reason == "the file is empty"

    cut = make_day(tmp_path / "cut", views=("trades",))
    packed = zip_up(trades_file(cut))
    packed.write_bytes(packed.read_bytes()[: packed.stat().st_size // 2])
    assert "damaged or truncated" in refusal(cut).reason


def test_bad_member_name_is_unreadable(tmp_path):
    path = trades_file(tmp_path, ".zip")
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("\u00e9.csv", ROWS["trades"])  # sets the UTF-8 name flag
    path.write_bytes(path.read_bytes().replace("\u00e9".encode(), b"\xff\xfe"))
    assert "damaged or truncated" in refusal(tmp_path).reason


@pytest.mark.parametrize(
    "view, old, new",
    [
        ("trades", "101.00000001", "1.0000000000000000000e-30"),  # reads as 2e9
        ("trades", "202.00000204", "1e-47"),  # reads as 0
        ("aggTrades", "6.00000006", "4e30"),
        ("aggTrades", "105.00000005", "5E+37"),
        ("klines", "9.90000009", "2E-87"),
        ("klines", "1.10000001", "11.0000001e-1"),
    ],
)
def test_exponent_notation_is_refused(tmp_path, view, old, new):
    for name, text in ROWS.items():
        write(tmp_path, name, text)
    write(tmp_path, view, ROWS[view].replace(old, new))
    assert "exponent notation is not supported" in refusal(tmp_path).reason


@pytest.mark.parametrize("step", [1, 2, 3, 7])
def test_exponent_is_found_across_scan_blocks(monkeypatch, step):
    monkeypatch.setattr(days, "_SCAN", step)
    for before in range(8):
        assert days._has_exponent(b"," * before + b"1e5")
        assert days._has_exponent(b"," * before + b"1E-5")
    assert not days._has_exponent(b"True,False,True\r\nFalse")


@pytest.mark.parametrize("value", ["0.00000000", "1.5", "7"])
def test_klines_ignore_may_be_a_decimal(tmp_path, value):
    write(tmp_path, "trades", ROWS["trades"])
    write(tmp_path, "klines", ROWS["klines"].replace(",0\n", f",{value}\n"))
    assert len(days.read_day(tmp_path, PAIR, DAY).candles) == 2


def test_running_out_of_memory_is_not_a_bad_file(tmp_path, monkeypatch):
    write(tmp_path, "trades", ROWS["trades"])

    def out_of_memory(*args, **kwargs):
        raise pa.ArrowMemoryError("malloc failed")

    monkeypatch.setattr(days.csv, "read_csv", out_of_memory)
    with pytest.raises(pa.ArrowMemoryError):
        days.read_day(tmp_path, PAIR, DAY)


@pytest.fixture
def locked():
    """Take every permission from a folder or file, and give it back afterwards."""
    taken = []

    def lock(path, mode=0):
        if WINDOWS:
            pytest.skip("needs Unix permissions")
        taken.append((path, path.stat().st_mode))
        path.chmod(mode)

    yield lock
    for path, mode in reversed(taken):
        path.chmod(mode)


@pytest.mark.parametrize("folder", ["spot", "spot/daily/trades", f"spot/daily/trades/{PAIR}"])
def test_a_trades_folder_that_cannot_be_listed_is_not_skipped(tmp_path, locked, folder):
    make_day(tmp_path)
    locked(tmp_path / folder)
    with pytest.raises(days.UnreadableFile) as raised:
        days.find_days(tmp_path)
    assert raised.value.path.is_relative_to(tmp_path / "spot")
    assert raised.value.reason == "cannot be listed: Permission denied"


def test_a_stray_file_among_the_pair_folders_is_ignored(tmp_path):
    make_day(tmp_path)
    (tmp_path / "spot/daily/trades/.DS_Store").write_text("x")
    assert days.find_days(tmp_path) == [(PAIR, DAY)]


def test_a_pair_day_without_its_trades_file_is_found(tmp_path):
    make_day(tmp_path)
    make_day(tmp_path, day="2026-08-01", views=("aggTrades",))
    make_day(tmp_path, pair="BBBUSDT", views=("klines",))
    make_day(tmp_path, pair="CCCUSDT", views=("aggTrades", "klines"))
    zip_up(tmp_path / f"spot/daily/klines/BBBUSDT/1m/BBBUSDT-1m-{DAY}.csv")
    for stray in ("notes.txt", f"{PAIR}-aggTrades-2026-09-01.zip.CHECKSUM"):
        (tmp_path / "spot/daily/aggTrades" / PAIR / stray).write_text("x")
    assert days.find_days(tmp_path) == [(PAIR, DAY)]
    assert days.without_trades(tmp_path) == [
        (PAIR, "2026-08-01"), ("BBBUSDT", DAY), ("CCCUSDT", DAY)
    ]
    assert days.without_trades(make_day(tmp_path / "whole")) == []
    assert days.without_trades(tmp_path / "nowhere") == []


@pytest.mark.parametrize("folder", ["klines/BBBUSDT/1m", "aggTrades/BBBUSDT"])
def test_a_folder_of_a_pair_without_trades_must_be_listable(tmp_path, locked, folder):
    """Else its days would be lost without a word. A pair with a trades file is
    reported when that is read.
    """
    make_day(tmp_path)
    make_day(tmp_path, pair="BBBUSDT", views=("aggTrades", "klines"))
    locked(tmp_path / "spot/daily" / folder)
    with pytest.raises(days.UnreadableFile) as raised:
        days.without_trades(tmp_path)
    assert raised.value.reason == "cannot be listed: Permission denied"
    make_day(tmp_path, pair="BBBUSDT", views=("trades",))
    assert days.without_trades(tmp_path) == []


@pytest.mark.parametrize(
    "folder", [f"spot/daily/klines/{PAIR}/1m", f"spot/daily/aggTrades/{PAIR}"]
)
def test_a_view_that_cannot_be_looked_for_is_not_absent(tmp_path, locked, folder):
    make_day(tmp_path)
    locked(tmp_path / folder)
    with pytest.raises(days.UnreadableFile) as raised:
        days.read_day(tmp_path, PAIR, DAY)
    assert raised.value.reason == "cannot be looked for: Permission denied"


def test_a_reason_carries_no_path(tmp_path, locked):
    make_day(tmp_path, views=("trades",))
    locked(trades_file(tmp_path))
    with pytest.raises(days.UnreadableFile) as raised:
        days.read_day(tmp_path, PAIR, DAY)
    assert "Permission denied" in raised.value.reason
    assert str(tmp_path) not in raised.value.reason
