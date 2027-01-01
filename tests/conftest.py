"""Tiny made-up pair-days in Binance's layout."""

import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

SCALE = 10**8

# On Windows chmod can only mark a file as read-only, and a test cannot send Ctrl-C.
WINDOWS = os.name == "nt"
unix_only = pytest.mark.skipif(WINDOWS, reason="needs Unix permissions or signals")


def _text(units):
    return f"{units // SCALE}.{units % SCALE:08d}"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(",".join(map(str, row)) + "\n" for row in rows)
    path.write_text(text, newline="\n")  # as in Binance's files, on every system


def make_day(
    root,
    pair="AAAUSDT",
    day="2026-07-01",
    n=600,
    seed=0,
    unit="us",
    views=("trades", "aggTrades", "klines"),
    whole_day=False,
) -> Path:
    """Write consistent `.csv` files for one pair-day under `root` and return `root`.

    Trades start at midnight, at most four seconds apart, so every minute between
    the first and the last has trades and a candle. Keep n below 40,000 or so to
    stay inside the day.

    With `whole_day`, the trades are spread over the day instead, so all 1,440
    minutes have trades and a candle. That needs n of about 4,000 or more.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    per_ms = {"ms": 1, "us": 1000}[unit]
    midnight = (date.fromisoformat(day) - date(1970, 1, 1)).days * 86_400_000

    # Runs of one to four trades share time, price and side: one aggregated trade.
    sizes = []
    while sum(sizes) < n:
        sizes.append(min(int(rng.integers(1, 5)), n - sum(sizes)))
    groups = len(sizes)
    if whole_day:
        assert groups >= 1440, "n too small to put a trade in every minute"
        minute = np.arange(groups) * 1440 // groups
        rank = np.arange(groups) - np.searchsorted(minute, minute)
        assert rank.max() < 60, "n too large for one day"
        times = midnight + minute * 60_000 + rank * 1000 + rng.integers(0, 1000, groups)
    else:
        times = midnight + np.cumsum(rng.integers(1, 4001, groups))
    assert times[-1] < midnight + 86_400_000, "n too large for one day"
    cents = np.abs(10_000 + np.cumsum(rng.integers(-3, 4, groups)))
    sides = rng.integers(0, 2, groups).astype(bool)
    thousandths = rng.integers(1, 5001, n)

    trades, aggs, minutes = [], [], {}
    row = 0
    for agg, size in enumerate(sizes):
        price = int(cents[agg]) * 1_000_000
        time = int(times[agg]) * per_ms
        maker = bool(sides[agg])
        first_id, total = 1000 + row, 0
        for _ in range(size):
            qty = int(thousandths[row]) * 100_000
            quote = price * qty // SCALE  # exact: the steps make it divide
            trades.append(
                (1000 + row, _text(price), _text(qty), _text(quote), time, maker, True)
            )
            minutes.setdefault(int(times[agg]) // 60_000, []).append(
                (price, qty, quote, maker)
            )
            total += qty
            row += 1
        aggs.append(
            (500 + agg, _text(price), _text(total), first_id, 999 + row, time, maker, True)
        )

    candles = []
    for minute, inside in sorted(minutes.items()):
        prices = [p for p, _, _, _ in inside]
        bought = [(q, a) for _, q, a, maker in inside if not maker]
        candles.append(
            (
                minute * 60_000 * per_ms,
                _text(prices[0]),
                _text(max(prices)),
                _text(min(prices)),
                _text(prices[-1]),
                _text(sum(q for _, q, _, _ in inside)),
                (minute + 1) * 60_000 * per_ms - 1,
                _text(sum(a for _, _, a, _ in inside)),
                len(inside),
                _text(sum(q for q, _ in bought)),
                _text(sum(a for _, a in bought)),
                0,
            )
        )

    daily = root / "spot" / "daily"
    if "trades" in views:
        _write(daily / "trades" / pair / f"{pair}-trades-{day}.csv", trades)
    if "aggTrades" in views:
        _write(daily / "aggTrades" / pair / f"{pair}-aggTrades-{day}.csv", aggs)
    if "klines" in views:
        _write(daily / "klines" / pair / "1m" / f"{pair}-1m-{day}.csv", candles)
    return root
