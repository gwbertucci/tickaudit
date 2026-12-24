"""The four rules that compare the trades file with the other two views.

Nothing is assumed to be sorted: every match goes through a sorted copy of the keys,
and spans are turned back into rows of the trades file.
"""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from tickaudit.days import PairDay
from tickaudit.result import RuleResult
from tickaudit.rules import _clock, _column, _missing, _number

_MINUTE_US = 60_000_000
_DAY_MINUTES = 1440

# first_row, last_row, detail
Spans = list[tuple[int, int, str]]


def _result(rule: str, spans: Spans, status: str = "fail", note: str = "") -> RuleResult:
    """The spans in file order. No spans: `pass`."""
    spans = sorted(spans, key=lambda span: span[:2])
    first, last, detail = zip(*spans) if spans else ((), (), ())
    table = pd.DataFrame(
        {
            "first_row": np.array(first, np.int64),
            "last_row": np.array(last, np.int64),
            "detail": list(detail),
        }
    )
    return RuleResult(rule, status if spans else "pass", table, note)


def _sorted(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows in order of their key, equal keys in file order, and the keys so."""
    order = np.argsort(keys, kind="stable")
    return order, keys[order]


def _runs(rows: np.ndarray, labels: np.ndarray) -> Iterator[tuple[int, int, int]]:
    """(first, last, label) of each run of consecutive `rows` that share a label."""
    if not len(rows):
        return iter(())
    new = np.ones(len(rows), bool)
    new[1:] = (rows[1:] != rows[:-1] + 1) | (labels[1:] != labels[:-1])
    start = np.flatnonzero(new)
    end = np.append(start[1:], len(rows)) - 1
    return zip(rows[start].tolist(), rows[end].tolist(), labels[start].tolist())


def _ends(
    before: np.ndarray, after: np.ndarray, order: np.ndarray
) -> Iterator[tuple[int, int, int, int]]:
    """For troubles given by two positions in the sorted order, the rows at them.

    Used where a trouble has no rows of its own: the two positions are the rows on
    either side of the hole, and one of them may be off the end of the file. Troubles
    with the same pair share their spans. Yields (first_row, last_row, index of the
    first trouble with the pair, number of troubles with it).
    """
    n = len(order)
    pairs = (before + 1) * (n + 1) + after
    _, index, count = np.unique(pairs, return_index=True, return_counts=True)
    for i, c in zip(index.tolist(), count.tolist()):
        at = [p for p in (int(before[i]), int(after[i])) if 0 <= p < n]
        rows = np.unique(order[at])
        for first, last, _ in _runs(rows, np.zeros(len(rows))):
            yield first, last, i, c


def _more(count: int, things: str) -> str:
    return f" (and {count - 1} more {things} here)" if count > 1 else ""


def _sums(values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The exact sum of each `values[lo:hi]`."""
    # No running total is larger than the sum of the absolute values. Below 2**62, far
    # more than the float sum can be out by, every one of them fits int64.
    if np.abs(values.astype(np.float64)).sum() >= 2.0**62:
        values = values.astype(object)  # Python integers: slower, but cannot overflow
    running = np.concatenate(([0], np.cumsum(values)))
    return running[hi] - running[lo]


def _reached(positions: np.ndarray, n: int) -> np.ndarray:
    """How many of the `positions` are at or before each of 0 to n - 1.

    The same as searching each row among the range starts, but far faster.
    """
    return np.cumsum(np.bincount(positions, minlength=n + 1))[:n]


class _Match:
    """Which trades each aggregated trade claims, by id."""

    def __init__(self, day: PairDay):
        self.ids = _column(day, "id")
        self.order, self.sid = _sorted(self.ids)
        self.first = day.aggs["first_id"].to_numpy()
        self.last = day.aggs["last_id"].to_numpy()
        self.agg_id = day.aggs["agg_id"].to_numpy()
        self.valid = self.first <= self.last
        # The claimed trades are sid[lo:hi]; a range that runs backwards claims none.
        self.lo = np.searchsorted(self.sid, self.first, "left")
        self.hi = np.where(
            self.valid, np.searchsorted(self.sid, self.last, "right"), self.lo
        )

    def owner(self, failing: np.ndarray) -> np.ndarray:
        """For each row, one failing aggregated trade that claims it, or -1.

        Only the failing ones are looked at, so that a row one of them claims is not
        given to a passing neighbour with an overlapping range.
        """
        owner = np.full(len(self.ids), -1, np.int64)
        usable = np.flatnonzero(failing & self.valid)
        if len(usable):
            usable = usable[np.argsort(self.first[usable], kind="stable")]
            ends = self.last[usable]
            # The last range begun at or before each id, and, where that one ends
            # too soon, the one that reaches furthest of those begun.
            k = _reached(self.lo[usable], len(self.ids)) - 1
            furthest = np.maximum.accumulate(ends)
            at = np.maximum.accumulate(
                np.where(ends == furthest, np.arange(len(usable)), 0)
            )
            covered = (k >= 0) & (self.sid <= furthest[k])
            pick = np.where(self.sid <= ends[k], k, at[k])
            owner[self.order] = np.where(covered, usable[pick], -1)
        return owner

    def spans(
        self,
        failing: np.ndarray,
        describe_agg: Callable[[int], str],
        trouble: np.ndarray | int = 0,
        describe_rows: Callable[[int, int], str] | None = None,
    ) -> Spans:
        """Spans of the rows the failing aggregated trades claim, and of the rest.

        `trouble` is below zero on a row that is wrong in itself, one number for each
        kind of wrong. A failing aggregated trade left with no row of its own is shown
        too.
        """
        owner = self.owner(failing)
        label = np.where(owner >= 0, owner, trouble)
        rows = np.flatnonzero((owner >= 0) | (label < 0))
        owners = label[rows]
        spans = [
            (first, last, describe_agg(k) if k >= 0 else describe_rows(first, last))
            for first, last, k in _runs(rows, owners)
        ]
        shown = np.zeros(len(failing), bool)
        shown[owners[owners >= 0]] = True
        orphans = np.flatnonzero(failing & ~shown)
        if len(orphans):
            lo, hi = self.lo[orphans], self.hi[orphans]
            # With no trades claimed, the hole is where first_id would be. One whose
            # trades all belong to others is shown by its two end trades.
            before = np.where(hi > lo, lo, lo - 1)
            after = np.where(hi > lo, hi - 1, lo)
            for a, b, i, count in _ends(before, after, self.order):
                detail = describe_agg(int(orphans[i])) + _more(count, "aggregated trades")
                spans.append((a, b, detail))
        return spans


_NO_AGGS = "There is no aggregated trades file for this pair-day."
_NO_CANDLES = "There is no candle file for this pair-day."


def agg_ids(day: PairDay) -> RuleResult:
    if day.aggs is None:
        return _missing("agg_ids", _NO_AGGS)
    match = _Match(day)
    sid = match.sid

    # How many ranges hold each id: those begun at or before it, less those over.
    held = _reached(match.lo[match.valid], len(sid)) - _reached(
        match.hi[match.valid], len(sid)
    )
    repeated = np.zeros(len(sid), bool)
    repeated[1:] = sid[1:] == sid[:-1]
    twice = repeated | np.append(repeated[1:], False)
    # -1 uncovered, -2 in more than one range, -3 repeated, -4 and -5 both.
    trouble = np.zeros(len(sid), np.int64)
    trouble[match.order] = -(np.where(held == 0, 1, 2 * (held > 1)) + 3 * twice)

    # Different ids present in each range, against the number it claims. The claim is
    # taken in uint64, less one, so that no damaged range can overflow it.
    seen = np.concatenate(([0], np.cumsum(~repeated)))
    present = seen[match.hi] - seen[match.lo]
    claimed_less_one = match.last.astype(np.uint64) - match.first.astype(np.uint64)
    short = (present == 0) | ((present - 1).astype(np.uint64) < claimed_less_one)
    failing = ~match.valid | short
    shared = np.concatenate(([0], np.cumsum(held > 1)))  # rows in more than one range

    def describe_agg(k: int) -> str:
        first, last = int(match.first[k]), int(match.last[k])
        name = f"aggregated trade {match.agg_id[k]}"
        if last < first:
            return f"{name}: last_id {last} is below first_id {first}"
        said = (
            f"{name}: first_id {first} to last_id {last} claims {last - first + 1} "
            f"trade ids, but the trades file has {present[k]} of them"
        )
        lo, hi = match.lo[k], match.hi[k]
        if repeats := hi - lo - present[k]:
            verb = "repeats" if repeats == 1 else "repeat"
            said += f"; {repeats} of its rows {verb} an id"
        if others := shared[hi] - shared[lo]:
            verb = "is" if others == 1 else "are"
            said += f"; {others} of its rows {verb} claimed by other aggregated trades too"
        return said

    def describe_rows(row: int, end: int) -> str:
        i = match.ids[row]
        left = np.searchsorted(sid, i, "left")
        times = np.searchsorted(sid, i, "right") - left
        claims = held[left]
        said = []
        if claims == 0:
            said.append(f"trade id {i} is covered by no aggregated trade")
        elif claims > 1:
            said.append(f"trade id {i} is in {claims} aggregated trades")
        if times > 1:
            said.append(f"trade id {i} appears {times} times in the trades file")
        text = "; ".join(said)
        if end > row and (more := len(np.unique(match.ids[row : end + 1])) - 1):
            text += f" (and {more} more {'id' if more == 1 else 'ids'} in the rows after it)"
        return text

    return _result("agg_ids", match.spans(failing, describe_agg, trouble, describe_rows))


def _side(maker: bool) -> str:
    return "taker sell" if maker else "taker buy"


def agg_values(day: PairDay) -> RuleResult:
    if day.aggs is None:
        return _missing("agg_values", _NO_AGGS)
    match = _Match(day)
    lo, hi, n = match.lo, match.hi, len(match.sid)
    some = hi > lo  # one with no trades at all is for agg_ids

    # For each field: the sorted position of the first trade that differs, if any.
    fields = []
    for label, name, show in (
        ("price", "price", _number), ("side", "maker", _side), ("time", "us", _clock)
    ):
        values = _column(day, name)[match.order]
        published = day.aggs[name].to_numpy()
        changes = np.append(np.flatnonzero(values[1:] != values[:-1]) + 1, n)
        start = np.minimum(lo, n - 1)
        # If the first trade agrees, the first that differs is at the next change.
        at = np.where(
            values[start] != published,
            lo,
            changes[np.searchsorted(changes, start, "right")],
        )
        fields.append((label, show, published, values, at, some & (at < hi)))

    qty = _column(day, "qty")[match.order]
    published_qty = day.aggs["qty"].to_numpy()
    total = _sums(qty, lo, hi)
    wrong_qty = some & (total != published_qty).astype(bool)

    failing = wrong_qty.copy()
    for *_, differs in fields:
        failing |= differs

    def describe(k: int) -> str:
        said = []
        for label, show, published, values, at, differs in fields:
            if differs[k]:
                said.append(
                    f"{label} is {show(published[k])} in aggTrades but "
                    f"{show(values[at[k]])} on trade {match.sid[at[k]]}"
                )
        if wrong_qty[k]:
            said.append(
                f"quantity is {_number(published_qty[k])} in aggTrades but the trades "
                f"add up to {_number(total[k])}"
            )
        return f"aggregated trade {match.agg_id[k]}: {'; '.join(said)}"

    return _result("agg_values", match.spans(failing, describe))


class _Minutes:
    """The trades by the minute their time falls in."""

    def __init__(self, day: PairDay):
        self.minute = _column(day, "us") // _MINUTE_US
        self.order, self.sorted = _sorted(self.minute)
        n = len(self.sorted)
        self.starts = np.flatnonzero(
            np.concatenate(([True], self.sorted[1:] != self.sorted[:-1]))
        )
        self.ends = np.append(self.starts[1:], n)
        self.present = self.sorted[self.starts]

    def spans(self, details: dict[int, str]) -> Spans:
        """The rows of each minute; for one with no trades, the rows either side."""
        keys = np.array(sorted(details), np.int64)
        rows = np.flatnonzero(np.isin(self.minute, keys))
        spans = [
            (first, last, details[m]) for first, last, m in _runs(rows, self.minute[rows])
        ]
        bare = keys[~np.isin(keys, self.present)]
        after = np.searchsorted(self.sorted, bare, "left")
        for first, last, i, count in _ends(after - 1, after, self.order):
            spans.append((first, last, details[int(bare[i])] + _more(count, "minutes")))
        return spans


def _minute(minute: int) -> str:
    return f"{np.datetime64(int(minute), 'm')} UTC"


def candle_values(day: PairDay) -> RuleResult:
    if day.candles is None:
        return _missing("candle_values", _NO_CANDLES)
    trades = _Minutes(day)
    order, starts, ends = trades.order, trades.starts, trades.ends
    price, qty, quote = (_column(day, n)[order] for n in ("price", "qty", "quote"))
    bought = ~_column(day, "maker")[order]  # the buyer was not the maker

    stamp = day.candles["minute"].to_numpy()
    near = np.minimum(np.searchsorted(trades.present, stamp), len(starts) - 1)
    traded = trades.present[near] == stamp

    summed = {
        "volume": qty,
        "quote_volume": quote,
        "taker_volume": np.where(bought, qty, 0),
        "taker_quote": np.where(bought, quote, 0),
    }
    rebuilt = {
        "open": price[starts],
        "high": np.maximum.reduceat(price, starts),
        "low": np.minimum.reduceat(price, starts),
        "close": price[ends - 1],
        "count": ends - starts,
    }
    for name, values in summed.items():
        rebuilt[name] = _sums(values, starts, ends)

    names = (
        "open", "high", "low", "close", "volume",
        "quote_volume", "count", "taker_volume", "taker_quote",
    )
    published = {name: day.candles[name].to_numpy() for name in names}
    differs = {}
    bad = np.zeros(len(stamp), bool)
    for name in names:
        differ = published[name] != rebuilt[name][near]
        # A minute without trades has no prices; its count and volumes must be zero.
        ghost = 0 if name in ("open", "high", "low", "close") else published[name] != 0
        differs[name] = np.where(traded, differ, ghost).astype(bool)
        bad |= differs[name]

    def show(name: str, value: int) -> str:
        return str(value) if name == "count" else _number(value)

    def describe(c: int) -> str:
        wrong = [name for name in names if differs[name][c]]
        if not traded[c]:
            has = ", ".join(f"{name} {show(name, published[name][c])}" for name in wrong)
            return f"the trades file has no trade in this minute, but klines has {has}"
        g = near[c]
        return "; ".join(
            f"{name} is {show(name, published[name][c])} in klines but "
            f"{show(name, rebuilt[name][g])} from the trades"
            for name in wrong
        )

    found: dict[int, dict[str, None]] = {}  # per minute, each different thing once
    for c in np.flatnonzero(bad).tolist():
        found.setdefault(int(stamp[c]), {})[describe(c)] = None
    details = {m: f"minute {_minute(m)}: {'; '.join(said)}" for m, said in found.items()}
    return _result("candle_values", trades.spans(details))


def candle_minutes(day: PairDay) -> RuleResult:
    """All 1,440 minutes of the day are judged, not only those the trades reach."""
    if day.candles is None:
        return _missing("candle_minutes", _NO_CANDLES)
    trades = _Minutes(day)
    stamp = day.candles["minute"].to_numpy()
    stamps, candles = np.unique(stamp, return_counts=True)
    midnight = int(np.datetime64(day.day, "m").astype(np.int64))

    found: dict[int, list[str]] = {}

    def say(minutes: np.ndarray, text: Callable[[int], str]) -> None:
        for i, minute in enumerate(minutes.tolist()):
            found.setdefault(minute, []).append(text(i))

    bare = ~np.isin(trades.present, stamps)
    count = (trades.ends - trades.starts)[bare]
    say(
        trades.present[bare],
        lambda i: f"{count[i]} {'trade' if count[i] == 1 else 'trades'} and no candle",
    )
    doubled = candles[candles > 1]
    say(stamps[candles > 1], lambda i: f"{doubled[i]} candles")
    outside = (stamps < midnight) | (stamps >= midnight + _DAY_MINUTES)
    say(stamps[outside], lambda i: f"a candle outside {day.day}")

    whole = np.arange(midnight, midnight + _DAY_MINUTES)
    quiet = whole[~np.isin(whole, trades.present)]
    reports = np.zeros(len(stamp), bool)
    for name in ("count", "volume", "quote_volume", "taker_volume", "taker_quote"):
        reports |= day.candles[name].to_numpy() != 0
    absent = ~np.isin(quiet, stamps)
    reporting = np.isin(quiet, stamp[reports])
    empty = ~absent & ~reporting
    listed = absent | empty  # one still reporting is for candle_values alone
    note = ""
    if len(quiet):
        note = (
            f"Minutes of the day with no trades in the trades file: {len(quiet)} "
            f"({absent.sum()} with no candle, {empty.sum()} with an empty candle, "
            f"{reporting.sum()} with a candle that still reports trades or volume, "
            "which candle_values fails). A quiet or halted market is not a fault in "
            "the file, but a file cut short looks the same."
        )

    if found:
        details = {m: f"minute {_minute(m)}: {'; '.join(s)}" for m, s in found.items()}
        return _result("candle_minutes", trades.spans(details), note=note)

    after = np.searchsorted(trades.sorted, quiet, "left")
    spans = []
    # Minutes that share a hole are next to each other in `quiet`.
    for first, last, i, many in _ends(after - 1, after, trades.order):
        hole = slice(i, i + many)
        if not listed[hole].any():
            continue
        if many == 1:
            when = f"minute {_minute(quiet[i])}"
        else:
            when = (
                f"{many} minutes from {_minute(quiet[i])} to {_minute(quiet[i + many - 1])}"
            )
        gone = absent[hole].sum()
        said = f"{gone} candle{'' if gone == 1 else 's'} absent, {empty[hole].sum()} empty"
        if others := reporting[hole].sum():
            said += f", {others} still reporting trades or volume"
        spans.append((first, last, f"no trades in {when}: {said}"))
    return _result("candle_minutes", spans, status="listed", note=note)


CROSS: dict[str, Callable[[PairDay], RuleResult]] = {
    rule.__name__: rule
    for rule in (agg_ids, agg_values, candle_values, candle_minutes)
}
