"""Windows of 17 trades: their features, and the generic random edits.

A window is one trade with eight on either side, as int64 price, quantity, side (1 where
the buyer was the maker) and time in microseconds.
"""

import numpy as np
import pandas as pd

WIDTH = 17
# The detector's training seeds. Here, so that they can be read without LightGBM.
SEEDS = range(5)
_C = WIDTH // 2
_OTHERS = [i for i in range(WIDTH) if i != _C]
_PRICE, _QTY, _SIDE, _TIME = range(4)

# An edit is an (operation, field) pair.
EDITS = frozenset(
    {
        ("offset", "price"), ("scale", "price"), ("copy", "price"), ("zero", "price"),
        ("scale", "qty"), ("copy", "qty"), ("zero", "qty"), ("flip", "side"),
        ("shift", "time"), ("copy", "time"), ("swap", "price_qty"),
    }
)
_FIELD = {"price": _PRICE, "qty": _QTY, "side": _SIDE, "time": _TIME}
_DRAWS = 100  # tries before a window is taken to be one that cannot be changed

# A price of zero lies minus the price away from the median, which would tell the
# price level. Distances stop here; an edit moves a price 1,000 steps at most.
_MOST_STEPS = 10_000
_NO_SIZE = -30.0  # for the log of a quantity of zero


def take(trades: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """The windows centred on these rows. Past either end the end row is repeated."""
    at = np.asarray(rows)[:, None] + np.arange(-_C, _C + 1)
    at = np.clip(at, 0, len(trades) - 1)
    out = np.empty((*at.shape, 4), np.int64)
    for field, name in enumerate(("price", "qty", "maker", "us")):
        out[:, :, field] = trades[name].to_numpy()[at]
    return out


def _run(equal: np.ndarray) -> np.ndarray:
    """How many are true from the first column on, before one is not."""
    return np.cumprod(equal, axis=1).sum(axis=1)


def _against_mean(
    centre: np.ndarray, others: np.ndarray, where: np.ndarray
) -> np.ndarray:
    """The centre less the mean of the marked others; zero where none is marked."""
    count = where.sum(axis=1)
    mean = (others * where).sum(axis=1) / np.maximum(count, 1)
    return np.where(count > 0, centre - mean, 0)


def features(win: np.ndarray, price_step: int) -> tuple[np.ndarray, list[str]]:
    """What a window shows without its price level, size, clock time or name."""
    columns = {}

    def add(name, values):
        columns[name] = values

    price = win[:, :, _PRICE].astype(np.float64)
    steps = (price - np.median(price, axis=1, keepdims=True)) / price_step
    steps = np.clip(steps, -_MOST_STEPS, _MOST_STEPS)
    qty = win[:, :, _QTY]
    size = np.log(np.maximum(qty, 1).astype(np.float64))
    size -= np.median(size, axis=1, keepdims=True)
    size[qty <= 0] = _NO_SIZE
    time = win[:, :, _TIME]
    gaps = np.diff(time, axis=1).astype(np.float64)
    gaps = np.sign(gaps) * np.log1p(np.abs(gaps))
    side = win[:, :, _SIDE]
    same_side = side == side[:, _C, None]
    # A trade the taker bought should not be below the one before, nor a sale above.
    way = np.where(side == 1, -1.0, 1.0)

    for i in range(WIDTH):
        away = i - _C
        who = "this trade"
        if away:
            who = f"the trade {abs(away)} {'before' if away < 0 else 'after'}"
        add(f"price of {who}, steps from the window median", steps[:, i])
        add(f"size of {who} against the window median, log", size[:, i])
        if away:
            add(f"{who} is on the same side", same_side[:, i])
    for i in range(1, WIDTH):  # the gap that ends at row i
        away = i - _C
        if away == 0:
            gap = "time since the trade before"
        elif away == 1:
            gap = "time to the trade after"
        elif away < 0:
            gap = f"time between the trades {1 - away} and {-away} before"
        else:
            gap = f"time between the trades {away - 1} and {away} after"
        add(f"{gap}, signed log", gaps[:, i - 1])

    centre = steps[:, _C]
    others = steps[:, _OTHERS]
    change_in = centre - steps[:, _C - 1]
    change_out = steps[:, _C + 1] - centre
    add("price change into this trade, steps", change_in)
    add("price change after this trade, steps", change_out)
    add("price against the median of the 8 before",
        centre - np.median(steps[:, :_C], axis=1))
    add("price against the median of the 8 after",
        centre - np.median(steps[:, _C + 1 :], axis=1))
    spike = centre - (steps[:, _C - 1] + steps[:, _C + 1]) / 2
    add("price against the two trades beside it", spike)
    above = np.maximum(centre - others.max(axis=1), 0)
    below = np.minimum(centre - others.min(axis=1), 0)
    add("steps outside the prices of the other rows", above + below)
    add("price change into this trade along its side, steps", way[:, _C] * change_in)
    add("price change after this trade along the next side, steps",
        way[:, _C + 1] * change_out)
    other_side = ~same_side[:, _OTHERS]
    same = same_side[:, _OTHERS]
    add("price against the mean of the same side",
        _against_mean(centre, others, same))
    add("price against the mean of the other side, along its side",
        way[:, _C] * _against_mean(centre, others, other_side))
    add("other rows on the same side", same.sum(axis=1))

    for what, values in (("price", steps), ("time", time), ("side", side)):
        equal = values == values[:, _C, None]
        add(f"run of equal {what} before", _run(equal[:, _C - 1 :: -1]))
        add(f"run of equal {what} after", _run(equal[:, _C + 1 :]))
    add("other rows at the same price", (others == centre[:, None]).sum(axis=1))

    mine = size[:, _C, None]
    theirs = size[:, _OTHERS]
    add("share of the other rows with a smaller size, equal ones counted half",
        (theirs < mine).mean(axis=1) + (theirs == mine).mean(axis=1) / 2)
    add("size against the largest of the other rows, log", size[:, _C] - theirs.max(axis=1))

    # How lively the moment is, without the trade itself.
    spread = others.max(axis=1) - others.min(axis=1)
    changes = np.abs(np.diff(steps, axis=1))
    changes = np.delete(changes, [_C - 1, _C], axis=1).mean(axis=1)
    add("price range of the other rows, steps", spread)
    add("mean price change between the other rows, steps", changes)
    add("spread of sizes of the other rows, log", np.abs(theirs).mean(axis=1))
    add("time from first to last row, log", np.log1p(np.abs(time[:, -1] - time[:, 0])))
    add("median time gap, signed log", np.median(gaps, axis=1))
    add("distance from the window's median price, divided by the other rows' "
        "price range plus one step", np.abs(centre) / (1 + spread))
    add("distance from the trades beside it, divided by the usual change plus one step",
        np.abs(spike) / (1 + changes))

    out = np.empty((len(win), len(columns)), np.float32)
    for i, values in enumerate(columns.values()):
        out[:, i] = values
    return out, list(columns)


def _between(rng: np.random.Generator, low: float, high: float) -> float:
    """Log-uniform from `low` to `high`."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _sign(rng: np.random.Generator) -> int:
    return 1 if rng.integers(2) else -1


def _on_step(price: float, step: int) -> int:
    return max(1, round(price / step)) * step


def _apply(pair, row: list, window: np.ndarray, step: int, grain: int, rng) -> list:
    """The centre row after one edit; unchanged where the edit has nothing to change."""
    operation, field = pair
    new = list(row)
    if operation == "swap":
        new[_PRICE], new[_QTY] = row[_QTY], row[_PRICE]
        return new
    at = _FIELD[field]
    if operation == "offset":
        move = round(_between(rng, 1, 1000)) * step
        new[at] = _on_step(row[at] + _sign(rng) * move, step)
    elif operation == "scale":
        value = row[at] * _between(rng, 1.5, 1000) ** _sign(rng)
        new[at] = _on_step(value, step) if at == _PRICE else max(1, round(value))
    elif operation == "copy":
        new[at] = int(window[_OTHERS[rng.integers(len(_OTHERS))], at])
    elif operation == "zero":
        new[at] = 0
    elif operation == "flip":
        new[at] = 1 - row[at]
    elif operation == "shift":
        new[at] = row[at] + _sign(rng) * round(_between(rng, 1000, 1e8) / grain) * grain
    else:
        raise ValueError(f"unknown edit: {pair}")
    return new


def _edit_row(row: list, window, step: int, grain: int, rng, allowed: list) -> tuple:
    """One draw of one to three different pairs, applied in turn to the centre row."""
    left, done = list(allowed), []
    wanted = min(int(rng.integers(1, 4)), len(left))
    for _ in range(_DRAWS):
        if len(done) == wanted:
            break
        pair = left[rng.integers(len(left))]
        new = _apply(pair, row, window, step, grain, rng)
        if new != row:
            row = new
            done.append(pair)
            left.remove(pair)
    return row, done


def edit(
    win: np.ndarray, price_step: int, rng: np.random.Generator, allowed=EDITS
) -> tuple[np.ndarray, list]:
    """Copies of the windows with one to three edits to each centre row, and the pairs
    used on each.

    A pair that changes nothing does not count and another is drawn. Where the edits
    cancel out, the window is drawn again. A window that no pair can change comes
    back as it was, with no pairs.
    """
    allowed = sorted(allowed)  # a set has no order to repeat a run by
    out = win.copy()
    used = []
    # A file in milliseconds is shifted by whole ones, or its unit would tell.
    grains = np.where((win[:, :, _TIME] % 1000 == 0).all(axis=1), 1000, 1)
    for i, window in enumerate(win):
        original = window[_C].tolist()
        for _ in range(_DRAWS):
            grain = int(grains[i])
            row, done = _edit_row(original, window, price_step, grain, rng, allowed)
            if row != original or not done:  # changed, or nothing can change it
                break
        if row == original:
            done = []
        out[i, _C] = row
        used.append(done)
    return out, used
