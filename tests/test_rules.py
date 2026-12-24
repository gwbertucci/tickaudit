import dataclasses
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from conftest import make_day

from tickaudit import days, rules

PAIR, DAY = "AAAUSDT", "2026-07-01"
MIDNIGHT = int(np.datetime64(DAY, "us").astype(np.int64))
FIVE, WHOLE = 300_000_000, 86_400_000_000  # five minutes and a day, in microseconds
ID, PRICE, QTY, QUOTE, TIME = 0, 1, 2, 3, 4
NAMES = [
    "trade_ids", "time_order", "time_in_day", "positive",
    "quote_amount", "grid", "silence",
]


def load(tmp_path, edit=None, n=600, whole_day=False):
    """A made-up day, its trades file changed by `edit` (a list of rows of text)."""
    make_day(tmp_path, n=n, views=("trades",), whole_day=whole_day)
    if edit:
        path = tmp_path / "spot" / "daily" / "trades" / PAIR / f"{PAIR}-trades-{DAY}.csv"
        rows = [line.split(",") for line in path.read_text().splitlines()]
        edit(rows)
        path.write_text("".join(",".join(row) + "\n" for row in rows))
    return days.read_day(tmp_path, PAIR, DAY)


def plus(text, amount):
    return f"{Decimal(text) + Decimal(amount):.8f}"


def spans(result):
    return list(zip(result.spans["first_row"], result.spans["last_row"]))


def shift_time(rows, start, microseconds):
    for row in rows[start:]:
        row[TIME] = str(int(row[TIME]) + microseconds)


def set_gap(rows, at, microseconds):
    gap = int(rows[at][TIME]) - int(rows[at - 1][TIME])
    shift_time(rows, at, microseconds - gap)


def first_time_change(rows, start=100):
    return next(i for i in range(start, len(rows)) if rows[i][TIME] != rows[i + 1][TIME])


def timed(times):
    """A day of trades at these microseconds after midnight."""
    trades = pd.DataFrame({"us": np.array(times, np.int64) + MIDNIGHT})
    return days.PairDay(PAIR, DAY, trades, None, None)


def steady(first, last):
    """Trades at `first`, at `last` and at least every five minutes between them."""
    return [*range(first, last, FIVE), last]


def test_the_seven_rules():
    assert list(rules.SINGLE) == NAMES


def test_clean_day_passes(tmp_path):
    day = load(tmp_path, n=5000, whole_day=True)
    for name, rule in rules.SINGLE.items():
        result = rule(day)
        assert (result.rule, result.status) == (name, "pass")
        assert list(result.spans.columns) == ["first_row", "last_row", "detail"]
        assert len(result.spans) == 0


def delete_row(rows):
    del rows[100]


def millisecond_time(rows):
    rows[100][TIME] = str(int(rows[100][TIME]) // 1000)


def zero_quantity(rows):
    rows[100][QTY] = "0.00000000"


def quote_off(rows):
    rows[100][QUOTE] = plus(rows[100][QUOTE], "0.00000001")


def price_off_step(rows):
    rows[100][PRICE] = plus(rows[100][PRICE], "0.001")


@pytest.mark.parametrize(
    "name, edit, span, n",
    [
        ("trade_ids", delete_row, (99, 100), 600),
        ("time_in_day", millisecond_time, (100, 100), 600),
        ("positive", zero_quantity, (100, 100), 600),
        ("quote_amount", quote_off, (100, 100), 600),
        ("grid", price_off_step, (100, 100), 2000),
    ],
)
def test_each_rule_fails_on_its_fault(tmp_path, name, edit, span, n):
    result = rules.SINGLE[name](load(tmp_path, edit, n))
    assert result.status == "fail"
    assert spans(result) == [span]
    assert result.spans["detail"].iloc[0]


def test_swapped_times_fail_time_order(tmp_path):
    at = []

    def swap(rows):
        i = first_time_change(rows)
        rows[i][TIME], rows[i + 1][TIME] = rows[i + 1][TIME], rows[i][TIME]
        at.append(i)

    result = rules.SINGLE["time_order"](load(tmp_path, swap))
    assert result.status == "fail"
    assert spans(result) == [(at[0], at[0] + 1)]


def test_equal_times_are_in_order(tmp_path):
    def same(rows):
        rows[101][TIME] = rows[100][TIME]

    assert rules.SINGLE["time_order"](load(tmp_path, same)).status == "pass"


@pytest.mark.parametrize(
    "offset, status",
    [(-1, "fail"), (0, "pass"), (86_400_000_000 - 1, "pass"), (86_400_000_000, "fail")],
)
def test_the_day_has_exact_edges(tmp_path, offset, status):
    midnight = int(np.datetime64(DAY, "us").astype(np.int64))

    def edit(rows):
        rows[100][TIME] = str(midnight + offset)

    assert rules.SINGLE["time_in_day"](load(tmp_path, edit)).status == status


@pytest.mark.parametrize("column", [PRICE, QTY, QUOTE])
@pytest.mark.parametrize("value", ["0.00000000", "-1.00000000"])
def test_positive_looks_at_all_three(tmp_path, column, value):
    def edit(rows):
        rows[100][column] = value

    assert spans(rules.SINGLE["positive"](load(tmp_path, edit))) == [(100, 100)]


def test_consecutive_rows_form_one_span(tmp_path):
    def edit(rows):
        rows[100][PRICE] = "0.00000000"
        for i in (101, 102, 200):
            rows[i][QTY] = "0.00000000"

    result = rules.SINGLE["positive"](load(tmp_path, edit))
    assert spans(result) == [(100, 102), (200, 200)]
    first, second = result.spans["detail"]
    assert "price" in first and "quantity" not in first  # describes row 100
    assert "quantity" in second


def test_deletion_span_touches_both_sides(tmp_path):
    day = load(tmp_path, delete_row)
    result = rules.SINGLE["trade_ids"](day)
    ((first, last),) = spans(result)
    assert (day.trades["id"][first], day.trades["id"][last]) == (1099, 1101)
    assert result.spans["detail"][0] == "id 1099 is followed by 1101"


def test_neighbouring_breaks_form_one_span(tmp_path):
    def edit(rows):
        del rows[102]
        del rows[100]

    result = rules.SINGLE["trade_ids"](load(tmp_path, edit))
    assert spans(result) == [(99, 101)]
    assert result.spans["detail"][0] == "id 1099 is followed by 1101"


def test_a_repeated_id_fails(tmp_path):
    def edit(rows):
        rows.insert(100, list(rows[100]))

    assert spans(rules.SINGLE["trade_ids"](load(tmp_path, edit))) == [(100, 101)]


@pytest.mark.parametrize(
    "gap, status",
    [(299_000_000, "pass"), (300_000_000, "pass"),
     (300_000_001, "listed"), (301_000_000, "listed")],
)
def test_silence_is_listed(gap, status):
    # A trade every five minutes from midnight on, but for the one gap.
    times = [i * FIVE for i in range(100)]
    times += steady(times[-1] + gap, WHOLE - 1)
    result = rules.SINGLE["silence"](timed(times))
    assert result.status == status
    assert spans(result) == ([(99, 100)] if status == "listed" else [])
    assert bool(result.note) == (status == "listed")


@pytest.mark.parametrize(
    "first, last, found",
    [
        (0, WHOLE - 1, []),
        (FIVE, WHOLE - FIVE, []),
        (FIVE + 1, WHOLE - FIVE, ["start"]),
        (FIVE, WHOLE - FIVE - 1, ["end"]),
        (2 * FIVE, WHOLE - 2 * FIVE, ["start", "end"]),
    ],
)
def test_silence_counts_the_edges_of_the_day(first, last, found):
    times = steady(first, last)
    result = rules.SINGLE["silence"](timed(times))
    rows = {"start": (0, 0), "end": (len(times) - 1,) * 2}
    assert spans(result) == [rows[edge] for edge in found]
    assert result.status == ("listed" if found else "pass")


def test_silence_edge_details():
    result = rules.SINGLE["silence"](timed(steady(600_500_000, WHOLE - 3_600_000_000)))
    assert result.spans["detail"].tolist() == [
        "no trade for 600.5 s from midnight to 2026-07-01T00:10:00.500000 UTC",
        "no trade for 3600.0 s from 2026-07-01T23:00:00.000000 UTC to midnight",
    ]


def test_silence_at_an_edge_and_beside_it_are_both_named():
    result = rules.SINGLE["silence"](timed([2 * FIVE, *steady(4 * FIVE, WHOLE - 1)]))
    assert spans(result) == [(0, 0), (0, 1)]
    assert [text.split(" UTC")[0] for text in result.spans["detail"]] == [
        "no trade for 600.0 s from midnight to 2026-07-01T00:10:00.000000",
        "no trade for 600.0 s after 2026-07-01T00:10:00.000000",
    ]


def test_silence_edges_go_by_time_not_by_row():
    times = steady(0, WHOLE - 1)
    times[0], times[-1] = times[-1], times[0]  # out of order, but nothing is cut short
    result = rules.SINGLE["silence"](timed(times))
    assert (0, 0) not in spans(result)
    assert (len(times) - 1,) * 2 not in spans(result)


def test_silence_edges_leave_out_times_outside_the_day():
    # The first and last rows carry times far outside: time_in_day fails them, and the
    # edges are judged by the trades that are inside.
    inside = steady(2 * FIVE, WHOLE - 2 * FIVE)
    result = rules.SINGLE["silence"](timed([-MIDNIGHT, *inside, 10 * WHOLE]))
    last = len(inside)
    assert spans(result) == [(0, 1), (1, 1), (last, last), (last, last + 1)]
    texts = result.spans["detail"].tolist()
    assert texts[1].startswith("no trade for 600.0 s from midnight")
    assert texts[2].startswith("no trade for 600.0 s from") and "to midnight" in texts[2]


def test_silence_at_the_exact_ends_of_the_day():
    # A trade at midnight belongs to the day it opens; the next midnight does not.
    opening = rules.SINGLE["silence"](timed([0, *steady(2 * FIVE, WHOLE - 1)]))
    assert spans(opening) == [(0, 1)]  # the gap after it, and none before it
    cut = steady(0, WHOLE - 2 * FIVE)
    closing = rules.SINGLE["silence"](timed([*cut, WHOLE]))
    assert (len(cut) - 1,) * 2 in spans(closing)


NONE_INSIDE = (
    "No trade time falls inside the day, so a silence at its start or end cannot be "
    "judged."
)


def test_silence_without_a_trade_inside_the_day():
    # As in a file that carries another day's name: never a pass.
    whole = rules.SINGLE["silence"](timed(steady(-WHOLE, -1)))
    assert (whole.status, len(whole.spans), whole.note) == ("missing", 0, NONE_INSIDE)
    gap = rules.SINGLE["silence"](timed([-WHOLE, -WHOLE + 2 * FIVE]))
    assert (gap.status, spans(gap)) == ("listed", [(0, 1)])
    assert gap.note.startswith("Stretches of more") and gap.note.endswith(NONE_INSIDE)


@pytest.mark.parametrize("unit", ["us", "ms"])
def test_a_trades_file_cut_short_is_listed(tmp_path, unit):
    make_day(tmp_path, n=5000, whole_day=True, unit=unit, views=("trades",))
    whole = days.read_day(tmp_path, PAIR, DAY)
    assert rules.SINGLE["silence"](whole).status == "pass"
    cut = dataclasses.replace(whole, trades=whole.trades.iloc[:4000])
    found = {name: rule(cut).status for name, rule in rules.SINGLE.items()}
    assert found == dict.fromkeys(NAMES, "pass") | {"silence": "listed"}
    assert spans(rules.SINGLE["silence"](cut)) == [(3999, 3999)]
    late = dataclasses.replace(whole, trades=whole.trades.iloc[1000:].reset_index(drop=True))
    assert spans(rules.SINGLE["silence"](late)) == [(0, 0)]


@pytest.mark.parametrize(
    "values, step",
    [
        ([3_000_000, 5_000_000], 10**6),
        ([10**8, 7 * 10**8], 10**8),
        ([1_000_000, 1_000_001], None),
        ([0, 0, 0], None),
        ([], None),
        ([0, 2000], 1000),
        (list(range(1000, 1_000_000, 1000)) + [1001], 1000),
        (list(range(1000, 999_000, 1000)) + [1001] * 2, None),
        (list(range(1000, 999_000, 1000)) + [1100] * 2, 100),
        # Off-step rows are forgiven only when 10 different values sit on the step.
        ([k * 10**4 for k in range(1, 11)] * 1000 + [10**4 + 100], 10**4),
        ([k * 10**4 for k in range(1, 10)] * 1000 + [10**4 + 100], 100),
        # Every value on the step needs no variety.
        ([10**8] * 600, 10**8),
        ([0] * 9999 + [300_000_000], 10**8),
    ],
)
def test_infer_step(values, step):
    assert rules.infer_step(np.array(values, np.int64)) == step


def test_grid_looks_at_quantities(tmp_path):
    def edit(rows):
        rows[100][QTY] = plus(rows[100][QTY], "0.00000001")

    assert spans(rules.SINGLE["grid"](load(tmp_path, edit, 2000))) == [(100, 100)]


def eighth_decimals(column):
    def edit(rows):
        rng = np.random.default_rng(1)
        for row in rows:
            row[column] = plus(row[column], Decimal(int(rng.integers(1, 10**8))) / 10**8)

    return edit


@pytest.mark.parametrize("column", [PRICE, QTY])
def test_grid_missing_when_unknown(tmp_path, column):
    result = rules.SINGLE["grid"](load(tmp_path, eighth_decimals(column)))
    assert result.status == "missing"
    assert result.note
    assert len(result.spans) == 0


def test_grid_fails_on_the_known_column_when_the_other_is_unknown(tmp_path):
    def edit(rows):
        eighth_decimals(PRICE)(rows)
        rows[100][QTY] = plus(rows[100][QTY], "0.00000001")

    result = rules.SINGLE["grid"](load(tmp_path, edit, 2000))
    assert result.status == "fail"
    assert spans(result) == [(100, 100)]
    assert "price" in result.note


def made(price, qty, quote):
    trades = pd.DataFrame(
        {n: np.array(v, np.int64) for n, v in
         (("price", price), ("qty", qty), ("quote", quote))}
    )
    return days.PairDay(PAIR, DAY, trades, None, None)


def test_large_quote_amount():
    day = made([12_257_446_000_000], [3_655_600_000], [448_083_195_976_000])
    assert rules.SINGLE["quote_amount"](day).status == "pass"
    day.trades["quote"] += 1
    assert rules.SINGLE["quote_amount"](day).status == "fail"


def test_exact_amounts_pass_however_fine_the_values():
    result = rules.SINGLE["quote_amount"](made([10**8, 1], [1, 10**8], [1, 1]))
    assert (result.status, result.note) == ("pass", "")


ROUNDING = (
    "Rows that differ from price times quantity by less than 0.00000001: {} of {}. "
    "Rounding to eight decimals would explain this, but a very small error in a "
    "price or quantity would look the same, so these rows cannot be checked to the "
    "last decimal."
)


def test_rounded_amounts_cannot_be_checked():
    # The first row is exact; the other two have more than eight decimals.
    day = made([10**8, 3, 7], [10**8, 5, 10**7], [10**8, 0, 1])
    result = rules.SINGLE["quote_amount"](day)
    assert result.status == "missing"
    assert len(result.spans) == 0
    assert result.note == (
        ROUNDING.format(2, 3)
    )


def test_a_wrong_amount_fails_beside_rounded_ones():
    day = made([10**8, 3, 10**8], [10**8, 5, 10**8], [10**8, 0, 10**8 + 1])
    result = rules.SINGLE["quote_amount"](day)
    assert result.status == "fail"
    assert spans(result) == [(2, 2)]
    assert result.spans["detail"][0] == (
        "quote amount 1.00000001 is not price 1 times quantity 1"
    )
    assert result.note == (
        ROUNDING.format(1, 3)
    )


def test_a_faulted_price_does_not_hide_behind_step_inference(tmp_path):
    def edit(rows):
        rows[100][PRICE] = plus(rows[100][PRICE], "0.00000001")
        rows[100][QTY] = "2.00000000"
        rows[100][QUOTE] = f"{Decimal(rows[100][PRICE]) * 2 - Decimal('2E-8'):.8f}"

    result = rules.SINGLE["quote_amount"](load(tmp_path, edit))
    assert result.status == "fail"
    assert spans(result) == [(100, 100)]


def check_against_python(rows):
    price, qty, quote = (np.array(column, np.int64) for column in zip(*rows))
    differences = [p * q - a * 10**8 for p, q, a in rows]
    wrong, rounded = rules._quote_check(price, qty, quote)
    assert wrong.tolist() == [abs(d) >= 10**8 for d in differences]
    assert rounded.tolist() == [0 < abs(d) < 10**8 for d in differences]
    return differences


def outcomes(differences):
    return (
        sum(d == 0 for d in differences),
        sum(0 < abs(d) < 10**8 for d in differences),
        sum(abs(d) >= 10**8 for d in differences),
    )


def test_quote_check_matches_python_integers_on_random_rows():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(3000):
        # p*q == a*10**8 by construction, with a anywhere up to int64.
        top = int(rng.integers(1, 32))
        x = int(rng.integers(1, 2**top))
        y = int(rng.integers(1, min(2**top, 9 * 10**18 // x) + 1))
        p, q, a = x * 10_000, y * 10_000, x * y
        sign = int(rng.choice([1, -1]))
        rows += [(sign * p, q, sign * a), (p, q, a + 1), (p, q, a - 1), (p + 1, q, a)]
        # Anything at all.
        rows.append(tuple(int(rng.integers(-(2**62), 2**62)) >> int(rng.integers(0, 62))
                          for _ in range(3)))
    assert min(outcomes(check_against_python(rows))) >= 1000


@pytest.mark.parametrize("size", [1, 10**6, 3 * 10**17])
def test_quote_check_at_the_rounding_limit(size):
    q = 10**9 + 7  # no factor in common with 10**8
    rows, wanted = [], []
    for d in (10**8 - 1, 10**8, 10**8 + 1, 1, 0):
        for sign in (1, -1):
            p = sign * d * pow(q, -1, 10**8) % 10**8 + size // 10**8 * 10**8
            a = (p * q - sign * d) // 10**8
            rows.append((p, q, a))
            rows.append((-p, q, -a))
            wanted += [sign * d, -sign * d]
    assert check_against_python(rows) == wanted


def test_quote_check_matches_python_integers_on_adversarial_rows():
    wraps = []
    for a in (0, 1, 12_345, 10**11):  # p*q - a*10**8 == 2**64
        wraps.append((2**56 + a * 390_625, 256, a))
        wraps.append((-(2**56 + a * 390_625), 256, -a))
    for a in (2 * 10**11, 10**12):  # p*q - a*10**8 == -2**64
        wraps.append((a * 390_625 - 2**56, 256, a))
    for p, q, a in wraps:
        assert abs(p * q - a * 10**8) == 2**64
    high, low = 2**63 - 1, -(2**63)
    extremes = [
        (high, high, high), (low, low, low), (low, -1, high), (high, 1, 0),
        (2**56, 2**56, 0), (-(2**60), 2**60, 0), (2**32, 2**32, 0),  # wrap to zero
        (2**56, 2**56 + 1, 1), (10**8, high, high), (high, 10**8, high),
        (10**8, low, low), (0, high, 0),
    ]
    assert outcomes(check_against_python(wraps + extremes))[0] == 4


def test_time_of_day_uses_the_files_own_day(tmp_path):
    day = dataclasses.replace(load(tmp_path), day="2026-07-02")
    result = rules.SINGLE["time_in_day"](day)
    assert spans(result) == [(0, 599)]


def test_flagged_rows_takes_failures_only(tmp_path):
    def edit(rows):
        rows[100][QTY] = "0.00000000"
        set_gap(rows, 300, 301_000_000)

    day = load(tmp_path, edit)
    results = [rules.SINGLE[name](day) for name in ("positive", "silence")]
    assert [r.status for r in results] == ["fail", "listed"]
    flagged = rules.flagged_rows(results, len(day.trades))
    assert flagged.dtype == bool and len(flagged) == 600
    assert np.flatnonzero(flagged).tolist() == [100]
    both = [rules.SINGLE["trade_ids"](load(tmp_path, delete_row))]
    assert np.flatnonzero(rules.flagged_rows(both, 599)).tolist() == [99, 100]


def note_of_grid(tmp_path, edit=None, n=2000):
    return rules.SINGLE["grid"](load(tmp_path, edit, n))


def test_one_round_value_does_not_make_the_step(tmp_path):
    day = made([10**8] * 9997 + [99_990_000] * 3, [10**8] * 10_000, [0] * 10_000)
    assert rules.infer_step(day.trades["price"].to_numpy()) == 10**4
    assert rules.SINGLE["grid"](day).status == "pass"


def test_grid_note_names_the_steps_on_a_pass(tmp_path):
    result = note_of_grid(tmp_path)
    assert (result.status, result.note) == (
        "pass", "Inferred steps: price 0.01, quantity 0.001."
    )


SHORT = (
    " This file has fewer than 1,000 rows, so a single off-step value cannot be "
    "told from a finer step."
)


@pytest.mark.parametrize("n, short", [(999, SHORT), (1000, "")])
def test_grid_note_warns_about_short_files(tmp_path, n, short):
    assert note_of_grid(tmp_path, n=n).note == (
        "Inferred steps: price 0.01, quantity 0.001." + short
    )


def test_grid_note_for_an_unknown_step(tmp_path):
    result = note_of_grid(tmp_path, eighth_decimals(PRICE))
    assert result.status == "missing"
    assert result.note == (
        "Inferred steps: price unknown, quantity 0.001. No price step coarser than "
        "0.00000001 fits every row, or 99.9% of rows with at least 10 different "
        "values, so whether prices sit on a step is not known."
    )


def test_grid_note_for_a_column_of_zeros(tmp_path):
    def edit(rows):
        for row in rows:
            row[QTY] = "0.00000000"

    result = note_of_grid(tmp_path, edit)
    assert result.status == "missing"
    assert result.note == (
        "Inferred steps: price 0.01, quantity unknown. Every quantity is zero, so no "
        "quantity step can be inferred."
    )


def detail_of(tmp_path, name, edit, n=600):
    return rules.SINGLE[name](load(tmp_path, edit, n)).spans["detail"].tolist()


def test_time_order_detail(tmp_path):
    def edit(rows):
        rows[100][TIME] = str(MIDNIGHT + 80_000_000_000)
        rows[101][TIME] = str(MIDNIGHT + 40_000_000)

    assert detail_of(tmp_path, "time_order", edit) == [
        "time goes back from 2026-07-01T22:13:20.000000 UTC to "
        "2026-07-01T00:00:40.000000 UTC"
    ]


def test_time_in_day_detail(tmp_path):
    def edit(rows):
        rows[100][TIME] = "1000"

    assert detail_of(tmp_path, "time_in_day", edit) == [
        "time 1000 is not inside 2026-07-01 UTC in the file's unit"
    ]


def test_positive_detail(tmp_path):
    def edit(rows):
        rows[100][PRICE] = "0.00000000"
        rows[100][QTY] = "-1.50000000"

    assert detail_of(tmp_path, "positive", edit) == ["price is 0, quantity is -1.5"]


def test_quote_amount_detail(tmp_path):
    def edit(rows):
        rows[100][PRICE], rows[100][QTY], rows[100][QUOTE] = (
            "12.34000000", "2.00000000", "99.00000000"
        )

    assert detail_of(tmp_path, "quote_amount", edit) == [
        "quote amount 99 is not price 12.34 times quantity 2"
    ]


def test_grid_detail(tmp_path):
    def edit(rows):
        rows[100][PRICE], rows[100][QTY] = "123.45600000", "1.00000050"

    assert detail_of(tmp_path, "grid", edit, 2000) == [
        "price 123.456 is off the step 0.01, "
        "quantity 1.0000005 is off the step 0.001"
    ]


def test_silence_detail_and_note():
    times = [i * 1_000_000 for i in range(100)]
    result = rules.SINGLE["silence"](timed(times + steady(400_000_000, WHOLE - 1)))
    assert result.spans["detail"].tolist() == [
        "no trade for 301.0 s after 2026-07-01T00:01:39.000000 UTC"
    ]
    assert result.note == (
        "Stretches of more than five minutes without a trade, counting from midnight "
        "to the first trade and from the last trade to midnight. They are listed to be "
        "known about: a quiet or halted market is not a fault in the file, but a file "
        "cut short looks the same. If time_in_day or time_order fails, a listed gap "
        "may come from those damaged times."
    )


@pytest.mark.parametrize("unit, n", [("ms", 600), ("us", 1), ("us", 2), ("ms", 1),
                                     ("ms", 2)])
def test_millisecond_and_tiny_days(tmp_path, unit, n):
    make_day(tmp_path, n=n, unit=unit, views=("trades",))
    day = days.read_day(tmp_path, PAIR, DAY)
    assert len(day.trades) == n
    # The trades stop within the hour, so only the silence after them is listed.
    found = {name: rule(day).status for name, rule in rules.SINGLE.items()}
    assert found == dict.fromkeys(NAMES, "pass") | {"silence": "listed"}
    assert spans(rules.SINGLE["silence"](day)) == [(n - 1, n - 1)]


def few_prices(distinct, off):
    """10,000 rows with `distinct` prices on 0.01, the first `off` moved by 0.000001."""
    price = [(100 + i % distinct) * 10**6 for i in range(10_000)]
    for i in range(off):
        price[i] += 100
    return made(price, [10**8] * 10_000, [0] * 10_000)


def coarser(name, plural, step, rows):
    return (
        f" Rows off the coarser {name} step {step}: {rows}. At least 99.9% of "
        f"{plural} sit on it, but too few different values were seen to tell whether "
        "those rows are faults."
    )


@pytest.mark.parametrize("off", [1, 10])
def test_grid_note_names_a_coarser_step_it_could_not_take(off):
    result = rules.SINGLE["grid"](few_prices(9, off))
    assert (result.status, len(result.spans)) == ("pass", 0)
    assert result.note == (
        "Inferred steps: price 0.000001, quantity 1."
        + coarser("price", "prices", "0.01", off)
    )


def test_grid_names_no_coarser_step_when_it_takes_it():
    result = rules.SINGLE["grid"](few_prices(10, 1))
    assert (result.status, spans(result)) == ("fail", [(0, 0)])
    assert result.note == "Inferred steps: price 0.01, quantity 1."


def test_grid_names_no_coarser_step_on_a_clean_file():
    result = rules.SINGLE["grid"](few_prices(9, 0))
    assert (result.status, result.note) == (
        "pass", "Inferred steps: price 0.01, quantity 1."
    )


def test_grid_names_the_largest_coarser_step_of_an_unknown_one():
    quantity = [10**8] * 9999 + [10**8 + 1]
    result = rules.SINGLE["grid"](made([10**8] * 10_000, quantity, [0] * 10_000))
    assert result.status == "missing"
    assert result.note.startswith("Inferred steps: price 1, quantity unknown.")
    assert result.note.endswith(coarser("quantity", "quantities", "1", 1))
