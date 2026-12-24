"""The seven rules that need only the trades file."""

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from tickaudit.days import PairDay
from tickaudit.result import RuleResult
from tickaudit.units import SCALE

_DAY_US = 86_400_000_000
_SILENCE_US = 300_000_000


def _result(
    rule: str,
    bad: np.ndarray,
    describe: Callable[[int], str],
    status: str = "fail",
    note: str = "",
) -> RuleResult:
    """One span per run of bad rows, described by its first row. No bad rows: `pass`."""
    edges = np.diff(np.concatenate(([0], bad.view(np.int8), [0])))
    first = np.flatnonzero(edges == 1)
    spans = pd.DataFrame(
        {
            "first_row": first,
            "last_row": np.flatnonzero(edges == -1) - 1,
            "detail": [describe(row) for row in first.tolist()],
        }
    )
    return RuleResult(rule, status if len(first) else "pass", spans, note)


def _missing(rule: str, note: str) -> RuleResult:
    spans = _result(rule, np.zeros(0, bool), str).spans
    return RuleResult(rule, "missing", spans, note)


def _both_sides(breaks: np.ndarray) -> np.ndarray:
    """Rows on either side of each break; `breaks[i]` lies between rows i and i+1."""
    bad = np.zeros(len(breaks) + 1, bool)
    bad[:-1] |= breaks
    bad[1:] |= breaks
    return bad


def _column(day: PairDay, name: str) -> np.ndarray:
    return day.trades[name].to_numpy()


def _number(units: int) -> str:
    whole, part = divmod(abs(int(units)), SCALE)
    return f"{'-' if units < 0 else ''}{whole}.{part:08d}".rstrip("0").rstrip(".")


def _clock(microseconds: int) -> str:
    return f"{np.datetime64(int(microseconds), 'us')} UTC"


def _midnight(day: PairDay) -> int:
    return int(np.datetime64(day.day, "us").astype(np.int64))


def trade_ids(day: PairDay) -> RuleResult:
    ids = _column(day, "id")
    return _result(
        "trade_ids",
        _both_sides(ids[1:] != ids[:-1] + 1),
        lambda i: f"id {ids[i]} is followed by {ids[i + 1]}",
    )


def time_order(day: PairDay) -> RuleResult:
    us = _column(day, "us")
    return _result(
        "time_order",
        _both_sides(us[1:] < us[:-1]),
        lambda i: f"time goes back from {_clock(us[i])} to {_clock(us[i + 1])}",
    )


def time_in_day(day: PairDay) -> RuleResult:
    # A time in the other unit is a thousand times off in `us`, so far outside.
    us = _column(day, "us")
    start = _midnight(day)
    time = _column(day, "time")
    return _result(
        "time_in_day",
        (us < start) | (us >= start + _DAY_US),
        lambda i: f"time {time[i]} is not inside {day.day} UTC in the file's unit",
    )


def positive(day: PairDay) -> RuleResult:
    columns = {
        "price": _column(day, "price"),
        "quantity": _column(day, "qty"),
        "quote amount": _column(day, "quote"),
    }
    bad = np.zeros(len(day.trades), bool)
    for values in columns.values():
        bad |= values <= 0

    def describe(i: int) -> str:
        return ", ".join(
            f"{name} is {_number(values[i])}"
            for name, values in columns.items()
            if values[i] <= 0
        )

    return _result("positive", bad, describe)


def infer_step(values: np.ndarray) -> int | None:
    """The largest power of ten, in units, that divides every value, or at least 99.9%
    of them with at least 10 different values on it.

    The second case forgives a few off-step values, and the 10 keeps one common round
    value from passing for the step. None if the answer is one unit, which divides
    everything, or if every value is zero.
    """
    return _steps(values)[0]


def _steps(values: np.ndarray) -> tuple[int | None, tuple[int, int] | None]:
    """The step of `infer_step`, and the largest coarser step that 99.9% of values sit
    on but too few different ones to be taken, with the number of rows off it.
    """
    if not values.any():
        return None, None
    step = coarser = None
    for power in range(1, 19):
        on_step = values % 10**power == 0
        count = np.count_nonzero(on_step)
        if 1000 * count < 999 * len(values):
            break
        # Once a step is refused, every coarser one is: it has no more values on it.
        if coarser or (count < len(values) and len(pd.unique(values[on_step])) < 10):
            coarser = 10**power, len(values) - count
        else:
            step = 10**power
    return step, coarser


def _quote_check(
    price: np.ndarray, qty: np.ndarray, quote: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which quote amounts are wrong, and which are off only as rounding could be.

    With L = price * qty and R = quote * 10**8, D = L - R decides: 0 matches,
    0 < |D| < 10**8 is within what rounding to eight decimals can do, and more is
    wrong. uint64 arithmetic wraps, so it gives D only up to a multiple of 2**64;
    read as int64 that is D itself while |D| < 2**63. The float products show when:
    each is within a relative 4 * 2**-53 of its side, and |R| < 2**90. So floats
    less than 2**62 apart mean |L| < 2**91, errors far below 2**62, and therefore
    |D| < 2**63. Floats further apart mean |D| is far above 10**8.
    """
    wrapped = price.astype(np.uint64) * qty.astype(np.uint64) - quote.astype(
        np.uint64
    ) * np.uint64(SCALE)
    difference = wrapped.view(np.int64)
    left = price.astype(np.float64) * qty.astype(np.float64)
    right = quote.astype(np.float64) * float(SCALE)
    close = np.abs(left - right) < 2.0**62
    wrong = ~close | (difference >= SCALE) | (difference <= -SCALE)
    return wrong, ~wrong & (difference != 0)


def quote_amount(day: PairDay) -> RuleResult:
    price, qty, quote = (_column(day, n) for n in ("price", "qty", "quote"))
    wrong, rounded = _quote_check(price, qty, quote)
    note = ""
    if rounded.any():
        note = (
            "Rows that differ from price times quantity by less than 0.00000001: "
            f"{np.count_nonzero(rounded)} of {len(rounded)}. Rounding to eight "
            "decimals would explain this, but a very small error in a price or "
            "quantity would look the same, so these rows cannot be checked to the "
            "last decimal."
        )
        if not wrong.any():
            return _missing("quote_amount", note)
    return _result(
        "quote_amount",
        wrong,
        lambda i: f"quote amount {_number(quote[i])} is not price "
        f"{_number(price[i])} times quantity {_number(qty[i])}",
        note=note,
    )


def grid(day: PairDay) -> RuleResult:
    columns = {"price": _column(day, "price"), "quantity": _column(day, "qty")}
    plurals = {"price": "prices", "quantity": "quantities"}
    found = {name: _steps(values) for name, values in columns.items()}
    steps = {name: step for name, (step, _) in found.items()}
    bad = np.zeros(len(day.trades), bool)
    for name, values in columns.items():
        if steps[name]:
            bad |= values % steps[name] != 0

    named = ", ".join(
        f"{name} {_number(step) if step else 'unknown'}" for name, step in steps.items()
    )
    note = f"Inferred steps: {named}."
    for name, values in columns.items():
        if steps[name]:
            continue
        if not values.any():
            note += f" Every {name} is zero, so no {name} step can be inferred."
        else:
            note += (
                f" No {name} step coarser than 0.00000001 fits every row, or 99.9% of "
                "rows with at least 10 different values, so whether "
                f"{plurals[name]} sit on a step is not known."
            )
    for name, (_, coarser) in found.items():
        if coarser:
            step, off = coarser
            note += (
                f" Rows off the coarser {name} step {_number(step)}: {off}. At least "
                f"99.9% of {plurals[name]} sit on it, but too few different values "
                "were seen to tell whether those rows are faults."
            )
    if len(day.trades) < 1000:
        note += (
            " This file has fewer than 1,000 rows, so a single off-step value cannot "
            "be told from a finer step."
        )
    if not all(steps.values()) and not bad.any():
        return _missing("grid", note)

    def describe(i: int) -> str:
        return ", ".join(
            f"{name} {_number(values[i])} is off the step {_number(steps[name])}"
            for name, values in columns.items()
            if steps[name] and values[i] % steps[name]
        )

    return _result("grid", bad, describe, note=note)


def _edge_silences(us: np.ndarray, start: int) -> list[tuple[int, int, str]] | None:
    """Spans for a silence before the first trade and after the last one.

    First and last go by time, among the trades inside the day, so that one damaged
    time at either end of the file does not decide them. None if no trade is inside.
    """
    inside = np.flatnonzero((us >= start) & (us < start + _DAY_US))
    if not len(inside):
        return None
    times = us[inside]
    first = int(inside[times.argmin()])
    last = int(inside[len(times) - 1 - times[::-1].argmax()])
    before, after = int(us[first]) - start, start + _DAY_US - int(us[last])
    spans = []
    if before > _SILENCE_US:
        detail = f"no trade for {before / 1e6:.1f} s from midnight to {_clock(us[first])}"
        spans.append((first, first, detail))
    if after > _SILENCE_US:
        detail = f"no trade for {after / 1e6:.1f} s from {_clock(us[last])} to midnight"
        spans.append((last, last, detail))
    return spans


def silence(day: PairDay) -> RuleResult:
    us = _column(day, "us")
    result = _result(
        "silence",
        _both_sides(us[1:] - us[:-1] > _SILENCE_US),
        lambda i: f"no trade for {(us[i + 1] - us[i]) / 1e6:.1f} s after {_clock(us[i])}",
        status="listed",
    )
    edges = _edge_silences(us, _midnight(day))
    unknown = (
        "No trade time falls inside the day, so a silence at its start or end cannot be "
        "judged."
    )
    if edges is None and result.status == "pass":
        return _missing("silence", unknown)
    if edges:
        found = pd.DataFrame(edges, columns=result.spans.columns)
        if len(result.spans):
            found = pd.concat([result.spans, found])
        result.spans = found.sort_values(["first_row", "last_row"], ignore_index=True)
        result.status = "listed"
    if result.status == "listed":
        result.note = (
            "Stretches of more than five minutes without a trade, counting from "
            "midnight to the first trade and from the last trade to midnight. They "
            "are listed to be known about: a quiet or halted market is not a fault "
            "in the file, but a file cut short looks the same. If time_in_day or "
            "time_order fails, a listed gap may come from those damaged times."
        ) + (f" {unknown}" if edges is None else "")
    return result


SINGLE: dict[str, Callable[[PairDay], RuleResult]] = {
    rule.__name__: rule
    for rule in (
        trade_ids, time_order, time_in_day, positive, quote_amount, grid, silence
    )
}


def flagged_rows(results: Iterable[RuleResult], n: int) -> np.ndarray:
    """Which of `n` rows lie in a span of a failed rule."""
    flagged = np.zeros(n, bool)
    for result in results:
        if result.status == "fail":
            for first, last in zip(result.spans["first_row"], result.spans["last_row"]):
                flagged[first : last + 1] = True
    return flagged
