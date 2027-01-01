"""Planted faults: what is damaged, what the truth file says, and what is left alone."""

import hashlib
import zipfile
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import SCALE, make_day

from tickaudit import faults
from tickaudit.days import read_day
from tickaudit.rules import quote_amount

A, B, C = "AAAUSDT", "BBBUSDT", "CCCUSDT"
PAIRS = [A, B]
DAY, NEXT = "2026-07-01", "2026-07-02"
ROWS = 32_000
STEP = 1_000_000  # the price step of the made-up days, 0.01
DAY_MS = 86_400_000
BLOCKS = {"price_coarse", "stale_price", "interpolated", "foreign_rows", "replay"}


def trades_path(root, pair=A, day=DAY):
    return root / "spot" / "daily" / "trades" / pair / f"{pair}-trades-{day}.csv"


def read_lines(root, pair=A, day=DAY):
    return trades_path(root, pair, day).read_bytes().splitlines(keepends=True)


def units(text):
    whole, part = text.split(b".")
    return int(whole) * SCALE + int(part.ljust(8, b"0"))


def fields(line):
    """id, price, qty, quote, time, maker, best."""
    f = line.rstrip(b"\r\n").split(b",")
    return (int(f[0]), *map(units, f[1:4]), int(f[4]), f[5], f[6])


def half_up(price, qty):
    return (price * qty + SCALE // 2) // SCALE


def edit(root, change, pair=A, day=DAY):
    """Rewrite a made-up trades file; `change` gets each row and its values."""
    path = trades_path(root, pair, day)
    rows = [line.split(",") for line in path.read_text().splitlines()]
    for i, row in enumerate(rows):
        change(i, row)
        price, qty = (units(row[n].encode()) for n in (1, 2))
        row[3] = "{}.{:08d}".format(*divmod(half_up(price, qty), SCALE))
    path.write_text("".join(",".join(row) + "\n" for row in rows), newline="\n")


def hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def small(root, pairs=PAIRS, days=(DAY,), n=4000, **options):
    for seed, pair in enumerate(pairs):
        for day in days:
            make_day(root, pair, day, n=n, seed=seed, **options)
    return root


def walk(root, out, truth, pair=A, day=DAY):
    """Compare the two files using only the truth: (kind, first, offset, old, new).

    `offset` is faulted position minus original position before the fault. Fails if
    a row outside every span is not its original, byte for byte.
    """
    old, new = read_lines(root, pair, day), read_lines(out, pair, day)
    mine = truth[(truth.pair == pair) & (truth.day == day)].sort_values("first_row")
    offset, done, found = 0, 0, []
    for kind, first, last in zip(mine.kind, mine.first_row, mine.last_row):
        assert new[done:first] == old[done - offset : first - offset], (kind, first)
        start = first - offset
        if kind == "deleted":
            assert last == first + 1
            assert [new[first], new[last]] == [old[start], old[start + 21]]
            assert fields(new[last])[0] - fields(new[first])[0] == 21
            was, now = old[start : start + 22], new[first : last + 1]
            found.append((kind, first, offset, was, now))
            offset -= 20
        elif kind == "duplicated":
            assert last == first + 1
            assert new[first] == new[last] == old[start]
            was, now = old[start : start + 1], new[first : last + 1]
            found.append((kind, first, offset, was, now))
            offset += 1
        else:
            span = new[first : last + 1]
            was = old[start : start + len(span)]
            assert span[0] != was[0] and span[-1] != was[-1], (kind, first)
            found.append((kind, first, offset, was, span))
        done = last + 1
    assert new[done:] == old[done - offset :]
    assert len(new) == len(old) + offset
    return found


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    small(root, n=ROWS)
    before = hashes(root)
    out = tmp_path_factory.mktemp("faulted")
    truth = faults.plant(root, out, PAIRS, [DAY])
    return root, out, truth, before


def test_kinds_are_as_designed():
    assert len(faults.KINDS) == 18
    assert all(name == kind.name for name, kind in faults.KINDS.items())
    lengths = {name: kind.length for name, kind in faults.KINDS.items()}
    assert {name for name, n in lengths.items() if n == 20} == BLOCKS | {"deleted"}
    assert {name for name, n in lengths.items() if n == 50} == {"time_shift", "time_copied"}
    by = {name: set(kind.reproduced_by) for name, kind in faults.KINDS.items()}
    offset_or_copy = {("offset", "price"), ("copy", "price")}
    names = ("price_offset", "price_nudge", "price_coarse", "stale_price", "interpolated")
    for name in names:
        assert by.pop(name) == offset_or_copy, name
    assert by == {
        "price_scale": {("scale", "price")},
        "price_special": {("zero", "price"), ("scale", "price")},
        "qty_scale": {("scale", "qty")},
        "qty_zero": {("zero", "qty")},
        "side_flip": {("flip", "side")},
        "price_qty_swap": {("swap", "price_qty")},
        "quote_wrong": set(),
        "foreign_rows": {("scale", "price"), ("scale", "qty")},
        "time_shift": {("shift", "time")},
        "time_copied": {("copy", "time")},
        "replay": {("copy", "price"), ("copy", "qty"), ("offset", "price")},
        "deleted": set(),
        "duplicated": set(),
    }


def test_all_kinds_planted(planted):
    _, out, truth, _ = planted
    columns = ["fault_id", "kind", "pair", "day", "first_row", "last_row"]
    assert list(truth.columns) == columns
    for pair in PAIRS:
        mine = truth[truth.pair == pair]
        assert Counter(mine.kind) == {kind: 10 for kind in faults.KINDS}
        gaps = mine.first_row.to_numpy()[1:] - mine.last_row.to_numpy()[:-1] - 1
        assert gaps.min() >= 100
    assert truth.fault_id.tolist() == list(range(360))
    order = truth.sort_values(["pair", "day", "first_row"]).fault_id
    assert order.tolist() == truth.fault_id.tolist()
    pd.testing.assert_frame_equal(pd.read_csv(out / "truth.csv"), truth, check_dtype=False)


def test_truth_points_at_the_damage(planted):
    root, out, truth, _ = planted
    for pair in PAIRS:
        assert len(walk(root, out, truth, pair)) == 180


def check_kind(kind, at, was, now, original, other):
    """What one fault of `kind` may have done. `at` is its first original row."""
    old, new = [fields(line) for line in was], [fields(line) for line in now]
    changed = [i for i, (o, n) in enumerate(zip(old, new)) if o != n]
    differs = {c for o, n in zip(old, new) for c in range(7) if o[c] != n[c]}
    for i in changed:
        if kind != "quote_wrong" and (old[i][1:3] != new[i][1:3]):
            assert new[i][3] == half_up(new[i][1], new[i][2])
    one = len(now) == 1
    (_, p, q, a, _, m, _), (_, price, qty, quote, _, maker, _) = old[0], new[0]
    if kind == "price_offset":
        assert one and differs <= {1, 3} and (price - p) % STEP == 0
        assert 3 <= abs(price - p) // STEP <= 20 and price > 0
    elif kind == "price_nudge":
        assert one and differs <= {1, 3} and abs(price - p) == STEP
    elif kind == "price_scale":
        assert one and differs <= {1, 3} and price in (p * 10, p // 10)
    elif kind == "price_coarse":
        assert len(now) <= 20 and differs <= {1, 3}
        for i in changed:
            assert new[i][1] % (10 * STEP) == 0
            assert abs(new[i][1] - old[i][1]) <= 5 * STEP
    elif kind == "price_special":
        assert one and differs <= {1, 3}
        assert price in (0, 9_999_999_000_000, 1_000_000)
    elif kind == "qty_scale":
        assert one and differs == {2, 3} and qty in (q * 10, q * 100, q * 1000)
    elif kind == "qty_zero":
        assert one and differs == {2, 3} and qty == 0 and quote == 0
    elif kind == "side_flip":
        assert one and differs == {5} and {m, maker} == {b"True", b"False"}
    elif kind == "price_qty_swap":
        assert one and (price, qty, quote) == (q, p, a)
    elif kind == "quote_wrong":
        assert one and differs == {3} and quote == (a * 101 + 50) // 100
    elif kind == "stale_price":
        assert len(now) <= 19 and differs <= {1, 3}
        prices = {n[1] for n in new}
        earlier = {fields(line)[1] for line in original[max(at - 19, 0) : at]}
        assert len(prices) == 1 and prices <= earlier
    elif kind == "interpolated":
        assert len(now) <= 18 and differs <= {1, 3}
        # A straight line rounded to the step: no bend of more than a step.
        line = [new[i][1] for i in range(len(new))]
        bends = [a - 2 * b + c for a, b, c in zip(line, line[1:], line[2:])]
        assert all(abs(bend) <= STEP for bend in bends)
        assert line == sorted(line) or line == sorted(line, reverse=True)
        assert all(new[i][1] % STEP == 0 for i in changed)
    elif kind == "foreign_rows":
        assert len(now) == 20 and differs <= {1, 2, 3}
        theirs = [fields(line)[1:3] for line in other]
        got = [n[1:3] for n in new]
        starts = [j for j in range(len(theirs) - 19) if theirs[j : j + 20] == got]
        assert starts
        assert abs(fields(other[starts[0]])[4] - old[0][4]) < 60_000_000
    elif kind == "replay":
        assert len(now) <= 20 and differs <= {1, 2, 3, 5}
        earlier = [fields(line) for line in original[at - 200 : at - 200 + len(now)]]
        assert [(n[1], n[2], n[5]) for n in new] == [(e[1], e[2], e[5]) for e in earlier]
    elif kind == "time_shift":
        assert len(now) == 50 and differs == {4}
        assert {n[4] - o[4] for o, n in zip(old, new)} == {2_000_000}
    elif kind == "time_copied":
        assert len(now) <= 49 and differs == {4}
        times = {n[4] for n in new}
        earlier = {fields(line)[4] for line in original[max(at - 49, 0) : at]}
        assert len(times) == 1 and times <= earlier


def test_each_kind_does_what_it_says(planted):
    """Both pairs: the second takes its foreign rows from one that is already planted."""
    root, out, truth, _ = planted
    for pair, donor in ((A, B), (B, A)):
        original, other = read_lines(root, pair), read_lines(root, donor)
        seen = set()
        for kind, first, offset, was, now in walk(root, out, truth, pair):
            if kind not in ("deleted", "duplicated"):
                check_kind(kind, first - offset, was, now, original, other)
            seen.add(kind)
        assert len(seen) == 18


def test_no_empty_faults(tmp_path):
    root = small(tmp_path / "source")

    def flatten(i, row):
        if i < 3000:
            row[1] = "100.00000000"

    edit(root, flatten)
    for seed in range(4):
        out = tmp_path / f"out{seed}"
        truth = faults.plant(root, out, PAIRS, [DAY], per_kind=1, seed=seed)
        found = walk(root, out, truth)
        assert len(found) == 18
        for kind, first, offset, was, now in found:
            if kind in ("price_coarse", "stale_price", "interpolated"):
                assert first - offset >= 2980, kind


def test_equal_price_and_quantity_is_not_swapped(tmp_path):
    root = small(tmp_path / "source")

    def equal(i, row):
        if i < 3500:
            row[2] = row[1]

    edit(root, equal)
    for seed in range(4):
        out = tmp_path / f"out{seed}"
        truth = faults.plant(root, out, PAIRS, [DAY], per_kind=1, seed=seed)
        for kind, first, offset, _, _ in walk(root, out, truth):
            if kind == "price_qty_swap":
                assert first - offset >= 3500


def test_quote_amount_recomputed(planted):
    _, out, truth, _ = planted
    for pair in PAIRS:
        spans = quote_amount(read_day(out, pair, DAY)).spans
        wrong = truth[(truth.pair == pair) & (truth.kind == "quote_wrong")]
        assert spans.first_row.tolist() == wrong.first_row.tolist()
        assert spans.last_row.tolist() == wrong.last_row.tolist()


def test_quote_amount_is_rounded_half_up(tmp_path):
    root = small(tmp_path / "source")

    def fine(i, row):
        row[2] = "0.00000050" if i % 2 else "0.00000049"
        row[1] = "101.01000000"

    edit(root, fine)
    edit(root, fine, pair=B)
    out = tmp_path / "out"
    kinds = {name: faults.KINDS[name] for name in ("price_offset", "price_nudge")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(faults, "KINDS", kinds)
        truth = faults.plant(root, out, PAIRS, [DAY])
    halves = 0
    for _, _, _, _, now in walk(root, out, truth):
        _, price, qty, quote, *_ = fields(now[0])
        assert quote == half_up(price, qty)
        halves += price * qty % SCALE >= SCALE // 2
    assert halves


def test_same_seed_same_files(tmp_path, planted):
    root, out, truth, _ = planted
    again = faults.plant(root, tmp_path / "again", PAIRS[::-1], [DAY])
    pd.testing.assert_frame_equal(again, truth)
    assert hashes(tmp_path / "again") == hashes(out)
    other = faults.plant(root, tmp_path / "other", PAIRS, [DAY], seed=1)
    assert not other.first_row.equals(truth.first_row)


def test_generator_is_stable_between_runs():
    """Seeded from text, not `hash()`, which changes with every run."""
    assert faults._generator(0, A, DAY).random() == 0.8916129789595768
    others = [(1, A, DAY), (0, B, DAY), (0, A, NEXT)]
    assert len({faults._generator(*key).random() for key in others}) == 3


def test_a_pair_day_does_not_depend_on_the_other_days(tmp_path):
    root = small(tmp_path / "source", days=(DAY, NEXT))
    both = faults.plant(root, tmp_path / "both", PAIRS, [NEXT, DAY], per_kind=1)
    alone = faults.plant(root, tmp_path / "alone", PAIRS, [NEXT], per_kind=1)
    order = both.sort_values(["pair", "day", "first_row"]).fault_id
    assert order.tolist() == both.fault_id.tolist() == list(range(72))
    columns = ["kind", "pair", "day", "first_row", "last_row"]
    pd.testing.assert_frame_equal(
        both[both.day == NEXT][columns].reset_index(drop=True), alone[columns]
    )
    for pair in PAIRS:
        assert read_lines(tmp_path / "both", pair, NEXT) == read_lines(
            tmp_path / "alone", pair, NEXT
        )


def test_original_untouched(planted):
    root, _, _, before = planted
    assert hashes(root) == before


def test_source_is_protected(tmp_path):
    root = small(tmp_path / "data" / "source")
    before = hashes(root)
    full = tmp_path / "full"
    full.mkdir()
    (full / "notes").write_text("kept")
    (tmp_path / "link").symlink_to(root)
    a_file = tmp_path / "file"
    a_file.write_text("")
    for out in (
        root, root / "faulted", root.parent, tmp_path / "link" / "x", full, a_file
    ):
        with pytest.raises(ValueError, match="out"):
            faults.plant(root, out, PAIRS, [DAY], per_kind=1)
    assert hashes(root) == before
    assert not (root / "faulted").exists() and not (root / "x").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert len(faults.plant(root, empty, PAIRS, [DAY], per_kind=1)) == 36


def test_other_views_are_linked_and_absent_ones_stay_absent(tmp_path):
    root = small(tmp_path / "source", pairs=[A], views=("trades", "klines"))
    small(root, pairs=[B], views=("trades", "aggTrades"))
    out = tmp_path / "out"
    faults.plant(root, out, PAIRS, [DAY], per_kind=1)
    daily = out / "spot" / "daily"
    linked = sorted(p for p in out.rglob("*") if p.is_symlink())
    assert linked == [
        daily / "aggTrades" / B / f"{B}-aggTrades-{DAY}.csv",
        daily / "klines" / A / "1m" / f"{A}-1m-{DAY}.csv",
    ]
    for link in linked:
        assert link.samefile(root / link.relative_to(out))
    assert not (daily / "aggTrades" / A).exists()
    assert not trades_path(out).is_symlink()


@pytest.mark.parametrize("winerror", [1314, 112])
def test_views_are_copied_where_windows_allows_no_links(tmp_path, monkeypatch, winerror):
    """1314: this account may not make links. 112: the disk is full."""
    root = small(tmp_path / "source")

    def refused(self, target):
        error = OSError(22, "refused")
        error.winerror = winerror
        raise error

    monkeypatch.setattr(faults.Path, "symlink_to", refused)
    if winerror != 1314:
        with pytest.raises(ValueError, match="refused.* incomplete"):
            faults.plant(root, tmp_path / "out", PAIRS, [DAY], per_kind=1)
        return
    faults.plant(root, tmp_path / "out", PAIRS, [DAY], per_kind=1)
    before, after = hashes(root), hashes(tmp_path / "out")
    views = [name for name in before if "trades" not in name]  # not aggTrades
    assert len(views) == 4 and all(before[name] == after[name] for name in views)


def test_untouched_lines_keep_their_bytes(tmp_path):
    """Zipped source, Windows line ends, unpadded numbers, no final line end."""
    root = small(tmp_path / "source", n=8000)
    for pair in PAIRS:
        path = trades_path(root, pair)
        text = path.read_bytes().replace(b"000000,", b",").replace(b"\n", b"\r\n")
        text = text.replace(b"True", b"true").removesuffix(b"\r\n")
        with zipfile.ZipFile(path.with_suffix(".zip"), "w") as archive:
            archive.writestr(path.name, text)
        path.unlink()
    out = tmp_path / "out"
    truth = faults.plant(root, out, PAIRS, [DAY], per_kind=2)
    with zipfile.ZipFile(trades_path(root).with_suffix(".zip")) as archive:
        old = set(archive.read(trades_path(root).name).splitlines(keepends=True))
    new = read_lines(out)
    changed = [i for i, line in enumerate(new) if line not in old]
    mine = truth[truth.pair == A]
    spans = list(zip(mine.first_row, mine.last_row))
    assert all(any(a <= i <= b for a, b in spans) for i in changed)
    assert all(line.endswith(b"\r\n") for line in new[:-1])
    assert len(read_day(out, A, DAY).trades) == len(new) == 8000 - 2 * 20 + 2


def test_last_row_without_a_line_end_can_be_repeated(tmp_path):
    root = small(tmp_path / "source", pairs=[A], n=300)
    path = trades_path(root)
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))
    target = tmp_path / "out" / path.name
    faults._write(path, target, 300, {299: {"copies": 2}})
    lines = target.read_bytes().split(b"\n")
    assert len(lines) == 301 and lines[-1] == lines[-2]


@pytest.mark.parametrize("unit, two_seconds", [("ms", 2000), ("us", 2_000_000)])
def test_two_seconds_in_either_time_unit(tmp_path, unit, two_seconds):
    root = small(tmp_path / "source", unit=unit)
    out = tmp_path / "out"
    truth = faults.plant(root, out, PAIRS, [DAY], per_kind=1)
    (shift,) = [f for f in walk(root, out, truth) if f[0] == "time_shift"]
    _, _, _, was, now = shift
    assert len(now) == 50
    assert {fields(n)[4] - fields(o)[4] for o, n in zip(was, now)} == {two_seconds}


def test_time_shift_stays_inside_the_day(tmp_path):
    root = small(tmp_path / "source", unit="ms")
    midnight = read_day(root, A, DAY).trades.time.iloc[0] // DAY_MS * DAY_MS

    def late(i, row):
        if i >= 1000:
            row[4] = str(midnight + DAY_MS - 1000)

    edit(root, late)
    for seed in range(4):
        out = tmp_path / f"out{seed}"
        truth = faults.plant(root, out, PAIRS, [DAY], per_kind=1, seed=seed)
        for kind, first, offset, _, _ in walk(root, out, truth):
            if kind == "time_shift":
                assert first - offset + 49 < 1000


def plant_only(names, root, out, pairs=PAIRS, **options):
    kinds = {name: faults.KINDS[name] for name in names}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(faults, "KINDS", kinds)
        return faults.plant(root, out, pairs, [DAY], **options)


@pytest.mark.parametrize(
    "prices, names",
    [
        # One price step above zero, and coarse rounding takes the low ones to zero.
        (("0.02", "0.03"), ["price_offset", "price_nudge", "price_coarse"]),
        # A tenth of these rounds to nothing.
        (("0.00000002", "0.00000003"), ["price_scale"]),
    ],
)
def test_prices_stay_above_zero(tmp_path, prices, names):
    root = small(tmp_path / "source", n=8000)

    def cheap(i, row):
        row[1] = prices[i % 2] if i < 4000 else f"1.0{3 + i % 2}"

    for pair in PAIRS:
        edit(root, cheap, pair=pair)
    out = tmp_path / "out"
    truth = plant_only(names, root, out)
    for kind, _, _, _, now in walk(root, out, truth):
        changed = [fields(line) for line in now]
        assert all(row[1] > 0 for row in changed), kind


def test_amounts_stay_readable(tmp_path):
    """A new amount too large for int64 units would make the whole file unreadable."""
    root = small(tmp_path / "source")

    def huge(i, row):
        row[1], row[2] = f"0.00000{100 + i % 7}", "5000000000.00000000"

    for pair in PAIRS:
        edit(root, huge, pair=pair)
    out = tmp_path / "out"
    plant_only(["qty_scale", "price_special"], root, out)
    assert len(read_day(out, A, DAY).trades) == 4000


def test_a_replay_reaches_back_into_the_original(tmp_path):
    """Crowded, so that replays reach into the rows of other replays."""
    root = small(tmp_path / "source", n=2200)
    original = read_lines(root)
    for seed in range(3):
        out = tmp_path / f"out{seed}"
        truth = plant_only(["replay"], root, out, seed=seed, spacing=50)
        for kind, first, offset, was, now in walk(root, out, truth):
            assert first >= 200
            check_kind(kind, first - offset, was, now, original, None)


def test_foreign_rows_come_from_the_original(tmp_path):
    """Crowded, so that the second pair takes rows the first one has had changed."""
    root = small(tmp_path / "source", n=600)
    original, donor = read_lines(root, B), read_lines(root, A)
    for seed in range(3):
        out = tmp_path / f"out{seed}"
        truth = plant_only(["foreign_rows"], root, out, seed=seed, spacing=0)
        for kind, first, offset, was, now in walk(root, out, truth, B):
            check_kind(kind, first - offset, was, now, original, donor)


def test_too_short_a_day(tmp_path):
    root = small(tmp_path / "source")
    with pytest.raises(ValueError, match=rf"{A} {DAY}: 4000 rows.*at least \d{{5}}"):
        faults.plant(root, tmp_path / "out", PAIRS, [DAY])
    assert not (tmp_path / "out" / "truth.csv").exists()


def test_a_day_that_cannot_take_a_fault(tmp_path):
    root = small(tmp_path / "source")

    def flat(i, row):
        row[1] = "100.00000000"

    edit(root, flat)
    with pytest.raises(ValueError, match=f"{A} {DAY}: no place"):
        faults.plant(root, tmp_path / "out", PAIRS, [DAY], per_kind=1)


def test_foreign_rows_need_every_pair_day(tmp_path):
    root = small(tmp_path / "source", days=(DAY, NEXT))
    trades_path(root, B, NEXT).unlink()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=f"{B} {NEXT}"):
        faults.plant(root, out, PAIRS, [DAY, NEXT], per_kind=1)
    for pairs in ([A], [A, A]):
        with pytest.raises(ValueError, match="two pairs"):
            faults.plant(root, out, pairs, [DAY], per_kind=1)
    assert not out.exists()


def test_every_choice_inside_a_kind_is_made(tmp_path):
    """Many crowded plantings, so that each allowed value is sure to be drawn."""
    root = small(tmp_path / "source", n=2000)
    names = ["price_offset", "price_nudge", "price_scale", "qty_scale", "price_special"]
    out = tmp_path / "out"
    truth = plant_only(names, root, out, per_kind=200, spacing=0)
    lines = {pair: (read_lines(root, pair), read_lines(out, pair)) for pair in PAIRS}
    seen = {name: set() for name in names}
    for fault in truth.itertuples():
        old, new = (fields(part[fault.first_row]) for part in lines[fault.pair])
        (price, qty), (was_price, was_qty) = new[1:3], old[1:3]
        if fault.kind in ("price_offset", "price_nudge"):
            seen[fault.kind].add((price - was_price) / STEP)
        elif fault.kind == "price_scale":
            seen[fault.kind].add(price / was_price)
        elif fault.kind == "qty_scale":
            seen[fault.kind].add(qty / was_qty)
        else:
            seen[fault.kind].add(price)
    assert seen == {
        "price_offset": {*range(-20, -2), *range(3, 21)},
        "price_nudge": {-1, 1},
        "price_scale": {0.1, 10},
        "qty_scale": {10, 100, 1000},
        "price_special": {0, 1_000_000, 9_999_999_000_000},
    }


def test_foreign_rows_come_from_every_other_pair(tmp_path):
    root = small(tmp_path / "source", pairs=[A, B, C], n=600)
    out = tmp_path / "out"
    truth = plant_only(["foreign_rows"], root, out, pairs=[A, B, C], spacing=0)
    theirs = {pair: [fields(x)[1:3] for x in read_lines(root, pair)] for pair in (A, B, C)}
    donors = set()
    for fault in truth[truth.pair == A].itertuples():
        span = read_lines(out)[fault.first_row : fault.last_row + 1]
        got = [fields(line)[1:3] for line in span]
        for pair in (B, C):
            if any(theirs[pair][j : j + 20] == got for j in range(581)):
                donors.add(pair)
    assert donors == {B, C}


def test_interpolated_prices_are_the_nearest_step_halves_upwards():
    def line(prices, step):
        clean = SimpleNamespace(price=np.array(prices), step=step)
        changes = faults._interpolated(clean, range(20), None)
        return [changes[row]["price"] for row in range(1, 19)]

    rising = [0] * 19 + [1000]
    assert line(rising, 100) == [int(10 * i / 19 + 0.5) * 100 for i in range(1, 19)]
    # Ends off the step put the whole line exactly half way between two steps.
    assert line([250] * 20, 100) == [300] * 18


@pytest.mark.parametrize("before_midnight, shifted", [(2_000_001, 50), (2_000_000, 0)])
def test_a_shift_onto_midnight_leaves_the_day(before_midnight, shifted):
    us = np.full(50, DAY_MS * 1000 - before_midnight)
    clean = SimpleNamespace(us=us, time=us)
    assert len(faults._time_shift(clean, range(50), None)) == shifted


def test_a_relative_source_gives_links_that_work(tmp_path, monkeypatch):
    small(tmp_path / "source")
    monkeypatch.chdir(tmp_path)
    faults.plant("source", "out", PAIRS, [DAY], per_kind=1)
    links = [p for p in (tmp_path / "out").rglob("*") if p.is_symlink()]
    assert len(links) == 4
    for link in links:
        assert link.samefile(tmp_path / "source" / link.relative_to(tmp_path / "out"))


def test_source_is_protected_under_another_letter_case(tmp_path):
    root = small(tmp_path / "source")
    if not (tmp_path / "SOURCE").exists():
        pytest.skip("this file system tells letter cases apart")
    with pytest.raises(ValueError, match="out"):
        faults.plant(root, tmp_path / "SOURCE" / "faulted", PAIRS, [DAY], per_kind=1)
    assert not (root / "faulted").exists()


def test_out_spelt_through_a_folder_that_is_not_there(tmp_path):
    root = small(tmp_path / "source")
    for name in ("full", "empty"):
        (tmp_path / name).mkdir()
    (tmp_path / "full" / "truth.csv").write_text("PRECIOUS")
    detour = tmp_path / "nope" / ".."
    with pytest.raises(ValueError, match="not an empty folder"):
        faults.plant(root, detour / "full", PAIRS, [DAY], per_kind=1)
    assert (tmp_path / "full" / "truth.csv").read_text() == "PRECIOUS"
    faults.plant(root, detour / "empty", PAIRS, [DAY], per_kind=1)
    assert (tmp_path / "empty" / "truth.csv").is_file()
    assert not (tmp_path / "nope").exists()


def test_out_inside_a_folder_the_source_links_to_is_refused(tmp_path):
    root = small(tmp_path / "source")
    store, empty = tmp_path / "store", tmp_path / "empty"
    (root / "spot").rename(store)
    (root / "spot").symlink_to(store)
    empty.mkdir()
    (store / "daily" / "klines" / C).symlink_to(empty)
    before = sorted(store.rglob("*"))
    for out in (store / "faulted", empty, empty / "faulted"):
        with pytest.raises(ValueError, match="out"):
            faults.plant(root, out, PAIRS, [DAY], per_kind=1)
    assert sorted(store.rglob("*")) == before and not list(empty.iterdir())


@pytest.mark.parametrize(
    "damage, said",
    [
        (lambda path: path.write_bytes(path.read_bytes()[:20_000]), "rows, too short"),
        (lambda path: path.write_text("1,damaged\n"), "not the expected CSV"),
    ],
    ids=["too short", "damaged"],
)
def test_a_failure_on_a_later_day_says_out_is_incomplete(tmp_path, damage, said):
    root = small(tmp_path / "source", days=(DAY, NEXT))
    path = trades_path(root, A, NEXT)
    damage(path)
    if said == "rows, too short":  # cut back to a whole line
        path.write_bytes(path.read_bytes().rsplit(b"\n", 1)[0] + b"\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=f"{said}.*incomplete.*emptied"):
        faults.plant(root, out, PAIRS, [DAY, NEXT], per_kind=1)
    assert trades_path(out).exists() and not (out / "truth.csv").exists()


def test_a_failure_before_anything_is_written_says_no_such_thing(tmp_path):
    root = small(tmp_path / "source")
    with pytest.raises(ValueError, match="too short") as error:
        faults.plant(root, tmp_path / "out", PAIRS, [DAY])
    assert "incomplete" not in str(error.value)


def test_damaged_views_do_not_stop_planting(tmp_path):
    """They are linked, never read."""
    root = small(tmp_path / "source")
    daily = root / "spot" / "daily"
    (daily / "aggTrades" / A / f"{A}-aggTrades-{DAY}.csv").write_text("damaged")
    (daily / "klines" / B / "1m" / f"{B}-1m-{DAY}.csv").write_text("")
    assert len(faults.plant(root, tmp_path / "out", PAIRS, [DAY], per_kind=1)) == 36


def test_repeated_days_count_once(tmp_path):
    root = small(tmp_path / "source")
    truth = faults.plant(root, tmp_path / "out", PAIRS, [DAY, DAY], per_kind=1)
    assert len(truth) == 36


def test_blank_lines_are_refused(tmp_path):
    """The reader skips them, so rows and lines would no longer match."""
    root = small(tmp_path / "source")
    path = trades_path(root)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\n\n", 1))
    with pytest.raises(ValueError, match="blank lines"):
        faults.plant(root, tmp_path / "out", PAIRS, [DAY], per_kind=1)
