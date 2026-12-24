"""Features, generic edits, the learned detector and its two baselines."""

import math
import os
import statistics
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_day
from tickaudit import audit, detector, windows
from tickaudit.days import PairDay, read_day
from tickaudit.rules import SINGLE

C = windows.WIDTH // 2
PRICE, QTY, SIDE, TIME = range(4)
STEP = 1_000_000  # the price step of the made-up days, 0.01
SMALL = 6000  # training rows of the small models
TRAIN = 3000  # rows of a training day where an edit must be found


def _read(tmp, day, pair="AAAUSDT", n=3000, seed=0, **how):
    make_day(tmp, pair=pair, day=day, n=n, seed=seed, views=("trades",), **how)
    return read_day(tmp, pair, day)


@pytest.fixture(scope="module")
def days(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("days")
    return [
        _read(tmp, day, n=n, seed=i)
        for i, (day, n) in enumerate(
            [("2026-07-01", 3000), ("2026-08-01", 3100), ("2026-09-01", 3200)]
        )
    ]


@pytest.fixture(scope="module")
def models(days, few_threads):
    return detector.fit_folds(days, _clean(days), seeds=range(2), max_rows=SMALL)


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    """On small data LightGBM's threads cost far more than they save."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(detector.PARAMS, "num_threads", 2)
        yield


@pytest.fixture
def few_trees(monkeypatch):
    """For tests of what a fit is given, which the number of trees does not touch."""
    monkeypatch.setattr(detector, "TREES", 5)


def _key(day):
    return day.pair, day.day


def _clean(days):
    return {_key(day): detector.clean_rows(day) for day in days}


def _every(days):
    """All rows of each day, as the rows to score."""
    return {_key(day): np.arange(len(day.trades)) for day in days}


def _repriced(day, price, pair=None):
    """The day with other prices and the quote amounts to match, so no rule flags it."""
    trades = day.trades.assign(price=price)
    trades["quote"] = trades["price"] * trades["qty"] // 10**8
    return PairDay(pair or day.pair, day.day, trades, None, None)


def _windows(n=500, seed=0):
    """Windows of prices that wander by a few steps, with every row different."""
    rng = np.random.default_rng(seed)
    win = np.empty((n, windows.WIDTH, 4), np.int64)
    win[:, :, PRICE] = (10_000 + rng.integers(-3, 4, (n, windows.WIDTH))) * STEP
    win[:, :, QTY] = rng.integers(1, 5001, (n, windows.WIDTH)) * 100_000
    win[:, :, SIDE] = rng.integers(0, 2, (n, windows.WIDTH))
    win[:, :, TIME] = 10**15 + np.cumsum(
        rng.integers(1, 4_000_000, (n, windows.WIDTH)), axis=1
    )
    return win


def _edit(win, allowed, seed=1):
    return windows.edit(win, STEP, np.random.default_rng(seed), frozenset(allowed))


def _column(features, names, name):
    return features[:, names.index(name)]


# windows


def test_take_repeats_the_end_rows():
    frame = pd.DataFrame(
        {
            "price": np.arange(5) + 100,
            "qty": np.arange(5) + 200,
            "maker": [True, False, True, False, True],
            "us": np.arange(5) + 300,
        }
    )
    win = windows.take(frame, np.array([0, 4]))
    assert win.shape == (2, 17, 4)
    assert win[0, :, PRICE].tolist() == [100] * 9 + [101, 102, 103] + [104] * 5
    assert win[1, :, QTY].tolist() == [200] * 5 + [201, 202, 203] + [204] * 9
    assert win[0, C].tolist() == [100, 200, 1, 300]


def test_features_have_no_scale():
    win = _windows()
    plain, names = windows.features(win, STEP)
    other = win.copy()
    other[:, :, PRICE] *= 10
    other[:, :, TIME] += 86_400_000_000
    moved, _ = windows.features(other, 10 * STEP)
    assert plain.dtype == np.float32 and plain.shape == (len(win), len(names))
    assert np.array_equal(plain, moved)


def test_feature_names_hide_nothing():
    _, names = windows.features(_windows(3), STEP)
    assert len(set(names)) == len(names)
    for name in names:
        for word in [*SINGLE, "pair", "day", "date"]:
            assert word not in name.lower(), name


def test_features_say_what_the_names_say():
    win = _windows(1)
    win[0, :, PRICE] = 10_000 * STEP
    win[0, C, PRICE] += 500 * STEP
    win[0, :, SIDE] = 0  # the taker bought
    win[0, :, QTY] = 100_000
    win[0, C, QTY] = 100_000 * 1000
    x, names = windows.features(win, STEP)
    value = {name: x[0, i] for i, name in enumerate(names)}
    assert value["price of this trade, steps from the window median"] == 500
    assert value["price change into this trade, steps"] == 500
    assert value["price change after this trade, steps"] == -500
    assert value["price change into this trade along its side, steps"] == 500
    assert value["steps outside the prices of the other rows"] == 500
    assert value["size of this trade against the window median, log"] == pytest.approx(
        np.log(1000), rel=1e-6
    )
    assert value[(
        "share of the other rows with a smaller size, "
        "equal ones counted half"
    )] == 1


def test_features_survive_zeros_and_hide_the_price_level():
    """A zeroed price lies minus the price away from the median: a price level."""
    found = []
    for level in (50_000, 80_000):
        win = _windows(20)
        win[:, :, PRICE] += (level - 10_000) * STEP
        win[:, C, PRICE] = 0
        win[:, C, QTY] = 0
        x, _ = windows.features(win, STEP)
        assert np.isfinite(x).all()
        found.append(x)
    assert np.array_equal(*found)


def _hard_windows(n=50, seed=3):
    """Windows with what is rare in clean files: times that go back, zeros, repeated
    prices, times and rows, and windows with no row on the other side.
    """
    rng = np.random.default_rng(seed)
    win = _windows(n, seed)
    win[:, :, PRICE] = (10_000 + rng.integers(-2, 3, (n, windows.WIDTH))) * STEP
    win[:, :, TIME] = 10**15 + rng.integers(-3, 4, (n, windows.WIDTH)) * 1000
    for field in (PRICE, QTY):
        win[:, :, field][rng.random((n, windows.WIDTH)) < 0.08] = 0
    win[::3, :, SIDE] = win[::3, C : C + 1, SIDE]  # one side only
    win[1::5, C, SIDE] = 1 - win[1::5, 0, SIDE]
    win[1::5, :C, SIDE] = win[1::5, 0:1, SIDE]
    win[1::5, C + 1 :, SIDE] = win[1::5, 0:1, SIDE]  # none on this trade's side
    win[2::7, : C + 3] = win[2::7, C : C + 1]  # runs, as past the start of a file
    win[3, C, PRICE] = 30_000 * STEP  # past the cut
    return win


def _plain_features(window, step):
    """Each value worked out from its name alone, one window at a time."""
    price, qty, side, time = (list(column) for column in zip(*window.tolist()))
    others = [i for i in range(17) if i != C]
    middle = statistics.median(price)
    steps = [max(-10_000, min(10_000, (p - middle) / step)) for p in price]
    logs = [math.log(max(q, 1)) for q in qty]
    middle = statistics.median(logs)
    size = [-30.0 if q <= 0 else log - middle for q, log in zip(qty, logs)]

    def signed_log(gap):
        return math.copysign(math.log1p(abs(gap)), gap)

    gaps = [signed_log(time[i] - time[i - 1]) for i in range(1, 17)]

    def who(i):
        return f"{abs(i - C)} {'before' if i < C else 'after'}"

    out = {}
    for i in range(17):
        trade = "this trade" if i == C else f"the trade {who(i)}"
        out[f"price of {trade}, steps from the window median"] = steps[i]
        out[f"size of {trade} against the window median, log"] = size[i]
        if i != C:
            out[f"{trade} is on the same side"] = float(side[i] == side[C])
    for i in range(1, 17):
        if i == C:
            name = "time since the trade before"
        elif i == C + 1:
            name = "time to the trade after"
        elif i < C:
            name = f"time between the trades {C - i + 1} and {C - i} before"
        else:
            name = f"time between the trades {i - C - 1} and {i - C} after"
        out[f"{name}, signed log"] = gaps[i - 1]

    centre = steps[C]
    rest = [steps[i] for i in others]
    way = [-1 if maker else 1 for maker in side]  # a maker buyer: the taker sold
    change_in, change_out = centre - steps[C - 1], steps[C + 1] - centre
    out["price change into this trade, steps"] = change_in
    out["price change after this trade, steps"] = change_out
    out["price against the median of the 8 before"] = centre - statistics.median(
        steps[:C]
    )
    out["price against the median of the 8 after"] = centre - statistics.median(
        steps[C + 1 :]
    )
    beside = centre - (steps[C - 1] + steps[C + 1]) / 2
    out["price against the two trades beside it"] = beside
    outside = 0.0
    if centre > max(rest):
        outside = centre - max(rest)
    if centre < min(rest):
        outside = centre - min(rest)
    out["steps outside the prices of the other rows"] = outside
    out["price change into this trade along its side, steps"] = way[C] * change_in
    after = "price change after this trade along the next side, steps"
    out[after] = way[C + 1] * change_out
    same = [steps[i] for i in others if side[i] == side[C]]
    opposite = [steps[i] for i in others if side[i] != side[C]]
    out["price against the mean of the same side"] = (
        centre - statistics.fmean(same) if same else 0.0
    )
    out["price against the mean of the other side, along its side"] = (
        way[C] * (centre - statistics.fmean(opposite)) if opposite else 0.0
    )
    out["other rows on the same side"] = len(same)
    for what, values in (("price", steps), ("time", time), ("side", side)):
        for where, order in (("before", range(C - 1, -1, -1)), ("after", range(C + 1, 17))):
            run = 0
            for i in order:
                if values[i] != values[C]:
                    break
                run += 1
            out[f"run of equal {what} {where}"] = run
    out["other rows at the same price"] = rest.count(centre)
    smaller = sum(size[i] < size[C] for i in others)
    equal = sum(size[i] == size[C] for i in others)
    half = "share of the other rows with a smaller size, equal ones counted half"
    out[half] = (smaller + equal / 2) / 16
    out["size against the largest of the other rows, log"] = size[C] - max(
        size[i] for i in others
    )
    spread = max(rest) - min(rest)
    usual = statistics.fmean(
        abs(steps[i] - steps[i - 1]) for i in range(1, 17) if C not in (i, i - 1)
    )
    out["price range of the other rows, steps"] = spread
    out["mean price change between the other rows, steps"] = usual
    out["spread of sizes of the other rows, log"] = statistics.fmean(
        abs(size[i]) for i in others
    )
    out["time from first to last row, log"] = math.log1p(abs(time[-1] - time[0]))
    out["median time gap, signed log"] = statistics.median(gaps)
    from_median = (
        "distance from the window's median price, divided by the other rows' "
        "price range plus one step"
    )
    out[from_median] = abs(centre) / (1 + spread)
    from_beside = (
        "distance from the trades beside it, divided by the usual change plus one step"
    )
    out[from_beside] = abs(beside) / (1 + usual)
    return out


def test_every_feature_is_what_its_name_says():
    win = _hard_windows()
    x, names = windows.features(win, STEP)
    side = win[:, :, SIDE]
    others = np.delete(side, C, axis=1) == side[:, C, None]
    assert others.all(axis=1).any() and (~others).all(axis=1).any()
    assert (np.diff(win[:, :, TIME]) < 0).any() and (win[:, C, PRICE] == 0).any()
    plain = [_plain_features(window, STEP) for window in win]
    assert sorted(names) == sorted(plain[0]) and len(names) == 93
    for i, name in enumerate(names):
        want = np.array([row[name] for row in plain], np.float32)
        assert x[:, i] == pytest.approx(want, rel=1e-5, abs=1e-5), name


# edits


def test_edit_changes_only_the_centre():
    win = _windows(2000)
    before = win.copy()
    new, pairs = _edit(win, windows.EDITS)
    assert np.array_equal(win, before)
    others = np.arange(windows.WIDTH) != C
    assert np.array_equal(new[:, others], win[:, others])
    assert len(pairs) == len(win)
    changed = (new != win).any(axis=(1, 2))
    assert changed.tolist() == [bool(used) for used in pairs]
    assert {len(used) for used in pairs} <= {0, 1, 2, 3}
    assert {1, 2, 3} <= {len(used) for used in pairs}
    assert all(len(set(used)) == len(used) for used in pairs)


def test_edit_respects_allowed():
    for removed in sorted(windows.EDITS):
        allowed = windows.EDITS - {removed}
        _, pairs = _edit(_windows(2000), allowed)
        used = {pair for row in pairs for pair in row}
        assert used == allowed, removed


def test_edit_that_changes_nothing_does_not_count():
    win = _windows(200)
    win[:] = win[:, C : C + 1]  # every row the same: nothing to copy
    copies = {("copy", "price"), ("copy", "qty"), ("copy", "time")}
    new, pairs = _edit(win, copies)
    assert np.array_equal(new, win) and pairs == [[]] * len(win)
    _, pairs = _edit(win, copies | {("flip", "side")})
    assert pairs == [[("flip", "side")]] * len(win)


def test_edit_draws_again_when_a_copy_changes_nothing():
    for odd in (0, windows.WIDTH - 1):  # before the trade, and after it
        win = _windows(500)
        win[:, :, PRICE] = 100 * STEP
        win[:, odd, PRICE] = 101 * STEP  # one row in 16 has another price
        _, pairs = _edit(win, {("copy", "price")})
        assert np.mean([bool(used) for used in pairs]) > 0.95


def test_edit_copies_from_every_other_row():
    win = _windows(2000)
    win[:, :, QTY] = np.arange(1, windows.WIDTH + 1)  # the size tells the row
    new, _ = _edit(win, {("copy", "qty")})
    taken = new[:, C, QTY] - 1
    assert set(taken.tolist()) == set(range(windows.WIDTH)) - {C}


def test_edit_draws_again_when_the_edits_cancel_out():
    win = _windows(500)
    win[:, :, PRICE] = 100 * STEP  # a copy can only undo an offset
    new, pairs = _edit(win, {("offset", "price"), ("copy", "price")})
    assert all(pairs)
    assert (new[:, C, PRICE] != 100 * STEP).all()


def test_edits_that_always_cancel_out_are_not_reported(monkeypatch):
    def cancelled(row, *rest):
        return list(row), [("flip", "side"), ("flip", "side")]

    monkeypatch.setattr(windows, "_edit_row", cancelled)
    win = _windows(3)
    new, pairs = _edit(win, windows.EDITS)
    assert np.array_equal(new, win) and pairs == [[]] * 3


def test_edit_sizes():
    win = _windows(4000)
    win[:, :, PRICE] += 90_000 * STEP  # room to move down by 1,000 steps
    old = win[:, C]

    def one(operation, field):
        new, pairs = _edit(win, {(operation, field)})
        done = np.flatnonzero([bool(used) for used in pairs])
        return done, new[done, C], old[done]

    _, new, was = one("offset", "price")
    steps = (new[:, PRICE] - was[:, PRICE]) / STEP
    assert (steps == np.round(steps)).all()
    assert np.abs(steps).min() == 1 and 900 < np.abs(steps).max() <= 1000
    assert 0.4 < (steps > 0).mean() < 0.6
    assert 0.25 < (np.abs(steps) <= 10).mean() < 0.45  # log-uniform, not uniform

    for field, column in (("price", PRICE), ("qty", QTY)):
        win[:, C, QTY] = 1000 * 100_000
        _, new, was = one("scale", field)
        factor = np.log(new[:, column] / was[:, column])
        assert np.log(1.49) < np.abs(factor).min() < np.log(1.7)
        assert np.log(600) < np.abs(factor).max() <= np.log(1001)
        assert 0.4 < (factor > 0).mean() < 0.6

    _, new, was = one("shift", "time")
    shift = new[:, TIME] - was[:, TIME]
    assert 1000 <= np.abs(shift).min() < 2000
    assert 5e7 < np.abs(shift).max() <= 1e8
    assert 0.4 < (shift > 0).mean() < 0.6
    assert (shift % 1000 != 0).mean() > 0.9  # not whole milliseconds in this file

    for field, column in (("price", PRICE), ("qty", QTY), ("time", TIME)):
        done, new, was = one("copy", field)
        assert (new[:, column] != was[:, column]).all()
        assert (win[done, :, column] == new[:, column, None]).any(axis=1).all()

    _, new, was = one("zero", "price")
    assert (new[:, PRICE] == 0).all()
    _, new, was = one("zero", "qty")
    assert (new[:, QTY] == 0).all()
    _, new, was = one("flip", "side")
    assert (new[:, SIDE] == 1 - was[:, SIDE]).all()
    _, new, was = one("swap", "price_qty")
    assert np.array_equal(new[:, PRICE], was[:, QTY])
    assert np.array_equal(new[:, QTY], was[:, PRICE])


def test_edit_keeps_prices_on_the_step_and_above_zero():
    win = _windows(2000)
    win[:, :, PRICE] = 3 * STEP
    win[:, :, QTY] = 3
    for pair in (("offset", "price"), ("scale", "price")):
        new, _ = _edit(win, {pair})
        price = new[:, C, PRICE]
        assert (price % STEP == 0).all() and price.min() == STEP
    new, _ = _edit(win, {("scale", "qty")})
    assert new[:, C, QTY].min() == 1  # not zero


def test_edit_shifts_whole_milliseconds_in_a_millisecond_file():
    """Else the unit of the time would give the edit away."""
    win = _windows(500)
    win[:, :, TIME] -= win[:, :, TIME] % 1000
    new, _ = _edit(win, {("shift", "time")})
    assert (new[:, C, TIME] % 1000 == 0).all()


# training


def _record_fit(monkeypatch):
    """Put a recorder in place of `fit`; what each call trained on and scored."""
    scored = []

    class Booster:
        def __init__(self, trained):
            self.trained = trained

        def predict(self, x):
            scored.append((self.trained, len(x)))
            return np.zeros(len(x))

    def fit(days, seed, clean, allowed, max_rows):
        return detector.Model(Booster(frozenset(d.day for d in days)), {})

    monkeypatch.setattr(detector, "fit", fit)
    return scored


def test_no_day_scores_itself(days, monkeypatch):
    other = PairDay("BBBUSDT", "2026-07-01", days[0].trades.iloc[:100], None, None)
    every = [*days, other]
    scored = _record_fit(monkeypatch)
    folds = detector.fit_folds(every, _clean(every), seeds=range(2))
    assert sorted(folds) == ["2026-07-01", "2026-08-01", "2026-09-01"]
    for held, fold in folds.items():
        assert len(fold) == 2
        for model in fold:
            assert model.booster.trained == set(folds) - {held}
    detector.score_folds(every, folds, _every(every))
    day_of = {len(d.trades): d.day for d in every}
    assert len(scored) == 2 * len(every)
    assert all(day_of[rows] not in trained for trained, rows in scored)


def test_fewer_than_two_calendar_days_is_refused(days):
    other = PairDay("BBBUSDT", days[0].day, days[0].trades, None, None)
    clean = _clean([days[0], other])
    with pytest.raises(ValueError, match="two calendar days"):
        detector.fit_folds([days[0], other], clean)
    with pytest.raises(ValueError, match="two calendar days"):
        detector.fit_forests([days[0], other], [0], clean)


def _with_zero_quantities(day, rows):
    trades = day.trades.copy()
    trades.loc[rows, "qty"] = 0
    return PairDay(day.pair, day.day, trades, None, None)


def _record_take(monkeypatch):
    taken, take = [], windows.take

    def record(trades, rows):
        taken.append((trades, np.asarray(rows)))
        return take(trades, rows)

    monkeypatch.setattr(windows, "take", record)
    return taken


@pytest.mark.usefixtures("few_trees")
def test_flagged_rows_never_train(days, monkeypatch):
    bad = np.arange(0, 3000, 3)
    damaged = [_with_zero_quantities(day, bad) for day in days[:2]]
    clean = _clean(damaged)
    taken = _record_take(monkeypatch)
    detector.fit(damaged, 0, clean, max_rows=SMALL)
    detector.fit_forests(damaged, [0], clean, max_rows=SMALL)
    assert len(taken) == 4
    for _, rows in taken:
        assert len(rows) and not np.isin(rows, bad).any()


@pytest.mark.usefixtures("few_trees")
def test_allowed_and_clean_reach_every_fit(days, monkeypatch):
    bad = [np.arange(i, 3000, 3 + i) for i in range(len(days))]  # others on each day
    damaged = [_with_zero_quantities(day, rows) for day, rows in zip(days, bad)]
    flagged = {id(day.trades): rows for day, rows in zip(damaged, bad)}
    allowed = frozenset({("flip", "side"), ("zero", "price")})
    given, edit = [], windows.edit

    def record(win, price_step, rng, allowed=windows.EDITS):
        given.append(allowed)
        return edit(win, price_step, rng, allowed)

    monkeypatch.setattr(windows, "edit", record)
    taken = _record_take(monkeypatch)
    detector.fit_folds(damaged, _clean(damaged), seeds=[0], allowed=allowed)
    assert given == [allowed] * 6  # three folds of two days
    assert len(taken) == 6
    for trades, rows in taken:
        assert not np.isin(rows, flagged[id(trades)]).any()


def _wrecked(day):
    """A day unlike the others in every column, its price step included."""
    trades = day.trades.assign(
        price=day.trades["price"] // (100 * STEP) * (100 * STEP) * 7,
        qty=day.trades["qty"] * 13,
        us=day.trades["us"] + np.arange(len(day.trades)) % 7 * 1_000_000,
        maker=~day.trades["maker"],
    )
    trades["quote"] = trades["price"] * trades["qty"] // 10**8
    return PairDay(day.pair, day.day, trades, None, None)


@pytest.mark.usefixtures("few_trees")
def test_wrecking_a_held_out_day_leaves_its_models_alone(days):
    held = days[1].day
    before, after = (
        detector.fit_folds(given, _clean(given), seeds=[0], max_rows=2000)[held][0]
        for given in (days[:2], [days[0], _wrecked(days[1])])
    )
    assert after.steps == before.steps == {"AAAUSDT": STEP}
    assert after.booster.model_to_string() == before.booster.model_to_string()


def test_isolation_learns_nothing_from_the_held_out_day(days, monkeypatch):
    learned, steps = [], []

    class Forest(detector.IsolationForest):
        def fit(self, x):
            learned.append(x)
            return super().fit(x)

    features = windows.features

    def record(win, price_step):
        steps.append(price_step)
        return features(win, price_step)

    monkeypatch.setattr(detector, "IsolationForest", Forest)
    monkeypatch.setattr(windows, "features", record)
    for given in (days[:2], [days[0], _wrecked(days[1])]):
        detector.fit_forests(given, [0], _clean(given), max_rows=600)
    # Folds hold out the first day, then the second; the second run wrecks the second.
    assert np.array_equal(learned[1], learned[3])
    assert not np.array_equal(learned[0], learned[2])
    assert steps == [STEP, STEP, 100 * STEP, STEP]


@pytest.mark.usefixtures("few_trees")
def test_fit_does_not_depend_on_the_order_of_the_days(days):
    given = [days[0], _stepped(days[1], "cent", "BBBUSDT")]
    first, second = (
        detector.fit(order, 0, _clean(given), max_rows=2000)
        for order in (given, given[::-1])
    )
    assert first.booster.model_to_string() == second.booster.model_to_string()


def test_no_row_left_to_learn_from_is_said_plainly(days):
    flagged = [_with_zero_quantities(day, slice(None)) for day in days[:2]]
    clean = _clean(flagged)
    with pytest.raises(ValueError, match="no row that passes the rules"):
        detector.fit(flagged, 0, clean)
    with pytest.raises(ValueError, match="no row that passes the rules"):
        detector.fit_forests(flagged, [0], clean)


@pytest.mark.usefixtures("few_trees")
def test_clean_rows_are_found_once(days, monkeypatch):
    found, clean_rows = [], detector.clean_rows
    monkeypatch.setattr(
        detector, "clean_rows", lambda day: found.append(day) or clean_rows(day)
    )
    fit_folds = detector.fit_folds
    monkeypatch.setattr(
        detector, "fit_folds",
        lambda days, clean: fit_folds(days, clean, seeds=range(2), max_rows=600),
    )
    audit.fit_days(days)
    assert len(found) == len(days)


@pytest.mark.usefixtures("few_trees")
def test_every_pair_day_gives_as_many_rows(days, monkeypatch):
    small = PairDay("BBBUSDT", days[0].day, days[0].trades.iloc[:500], None, None)
    given = [small, days[1], days[2]]
    taken = _record_take(monkeypatch)
    detector.fit(given, 0, _clean(given), max_rows=2400)
    assert sorted(len(rows) for _, rows in taken) == [500, 800, 800]
    assert all(len(set(rows)) == len(rows) for _, rows in taken)


def _stepped(day, name, pair="AAAUSDT"):
    """The made-up day with its prices on the step named: 0.01, 1.00, 0.0001 or none."""
    price = day.trades["price"]
    rows = np.arange(len(price))
    price = {
        "cent": price,
        "coarse": price // (100 * STEP) * (100 * STEP),
        "fine": price + rows % 100 * 10_000,
        "none": price + rows,
    }[name]
    return _repriced(day, price, pair)


@pytest.mark.parametrize(
    "training, step",
    [
        (["none", "cent"], STEP),  # a day with no step is left out
        (["fine", "cent", "cent"], STEP),  # the commonest
        (["cent", "fine"], STEP),  # a tie: the coarser
        (["cent", "coarse", "cent"], STEP),
        (["coarse", "cent"], 100 * STEP),
    ],
)
@pytest.mark.usefixtures("few_trees")
def test_price_step_of_a_pair(days, training, step):
    given = [_stepped(days[i % 2], name) for i, name in enumerate(training)]
    model = detector.fit(given, 0, _clean(given), max_rows=600)
    assert model.steps == {"AAAUSDT": step}
    assert detector.price_step(model.steps, _stepped(days[2], "fine")) == step


def test_a_day_is_read_at_the_coarser_of_its_step_and_its_pairs(days):
    steps = {"AAAUSDT": STEP}
    read = {
        name: detector.price_step(steps, _stepped(days[0], name))
        for name in ("coarse", "cent", "fine", "none")
    }
    assert read == {"coarse": 100 * STEP, "cent": STEP, "fine": STEP, "none": STEP}


@pytest.mark.usefixtures("few_trees")
def test_each_day_is_edited_and_read_at_its_step(days, tmp_path, monkeypatch):
    fourth = _read(tmp_path, "2026-10-01", seed=4)
    names = ["coarse", "cent", "cent", "none"]
    given = [_stepped(day, name) for day, name in zip([*days, fourth], names)]
    edited, read = [], []
    edit, features = windows.edit, windows.features

    def record_edit(win, price_step, rng, allowed=windows.EDITS):
        edited.append(price_step)
        return edit(win, price_step, rng, allowed)

    def record_features(win, price_step):
        read.append(price_step)
        return features(win, price_step)

    monkeypatch.setattr(windows, "edit", record_edit)
    monkeypatch.setattr(windows, "features", record_features)
    fine, coarse = STEP, 100 * STEP
    # By held-out day, the steps of the three training days; then of each day scored.
    # Without the coarse day the pair's step is the cent; with it and one cent day
    # there is a tie, which the coarser wins.
    training = [[fine] * 3, [coarse] * 3, [coarse] * 3, [coarse, fine, fine]]
    scored = [coarse, coarse, coarse, fine]

    models = detector.fit_folds(given, _clean(given), seeds=[0])
    detector.score_folds(given, models, _every(given))
    assert edited == [step for fold in training for step in fold]
    assert read == edited + scored

    read.clear()
    detector.fit_forests(given, [0], _clean(given), max_rows=600)
    assert read == edited


@pytest.mark.usefixtures("few_trees")
def test_price_step_without_a_training_step_is_the_scored_days_own(days):
    nothing = _stepped(days[0], "none", "CCCUSDT")
    given = [nothing, days[1]]
    model = detector.fit(given, 0, _clean(given), max_rows=600)
    assert model.steps == {"AAAUSDT": STEP}
    for pair in ("CCCUSDT", "DDDUSDT"):  # no day with a step, and no day at all
        assert detector.price_step(model.steps, _stepped(days[2], "coarse", pair)) == (
            100 * STEP
        )
        assert detector.price_step(model.steps, _stepped(days[2], "none", pair)) == 1


def test_no_shortcut_without_an_edit(days, monkeypatch):
    def nothing(win, price_step, rng, allowed=windows.EDITS):
        return win.copy(), [[("flip", "side")]] * len(win)

    monkeypatch.setattr(windows, "edit", nothing)
    model = detector.fit(days[:2], 0, _clean(days[:2]), max_rows=SMALL)
    held = days[2]
    x, label = detector.examples(
        held.trades, np.arange(3200), 3200, STEP, np.random.default_rng(5)
    )
    score = model.booster.predict(x)
    ranks = pd.Series(score).rank().to_numpy()
    ones = int(label.sum())
    auc = (ranks[label == 1].sum() - ones * (ones + 1) / 2) / ones / (len(label) - ones)
    assert ones == 1600 and 0.45 < auc < 0.55


def test_unchangeable_windows_are_not_edited_rows(days):
    flat = days[0].trades.iloc[:400].copy()
    flat["price"] = 100 * STEP
    x, label = detector.examples(
        flat, np.arange(400), 400, STEP, np.random.default_rng(0),
        frozenset({("copy", "price")}),
    )
    assert label.sum() == 0 and len(label) == len(x) == 200


# scoring


def test_finds_an_obvious_edit(tmp_path):
    """Larger days than elsewhere: with little to learn from, the rows beside a moved
    one outrank it. The bar comes from rows whose windows hold no moved row.
    """
    days = [
        _read(tmp_path, f"2026-0{m}-01", n=n, seed=m)
        for m, n in ((7, TRAIN), (8, TRAIN), (9, 3200))
    ]
    held = days[2]
    rows = np.arange(100, 3100, 100)
    trades = held.trades.copy()
    trades.loc[rows, "price"] += 500 * STEP
    moved = PairDay(held.pair, held.day, trades, None, None)
    clean = _clean(days[:2])
    models = [detector.fit(days[:2], seed, clean) for seed in range(2)]
    apart = np.abs(np.arange(len(trades))[:, None] - rows).min(axis=1) > windows.WIDTH // 2
    far = np.flatnonzero(apart)
    raw = detector.raw_scores(
        moved,
        detector.price_step(models[0].steps, moved),
        [model.booster.predict for model in models],
        np.arange(len(trades)),
    )
    scores = detector.mean_rank(raw, far)
    unedited = np.sort(scores[far])[::-1]
    threshold = unedited[len(unedited) // 10_000]
    assert (scores[rows] > threshold).mean() >= 0.9


def _forest_scores(days, max_rows=SMALL):
    """The isolation forest's scores of each day, from the other days."""
    forests = detector.fit_forests(days, [0], _clean(days), max_rows)
    out = {}
    for day in days:
        steps = detector._training_steps([d for d in days if d.day != day.day])
        raw = detector.raw_scores(
            day,
            detector.price_step(steps, day),
            [detector.forest_scorer(forest) for forest in forests[day.day]],
            np.arange(len(day.trades)),
        )
        out[_key(day)] = detector.mean_rank(raw, slice(None))
    return out


def test_short_and_flat_days(tmp_path):
    short = [_read(tmp_path, f"2026-0{m}-01", n=5) for m in (7, 8)]
    flat = [_read(tmp_path, f"2026-1{m}-01", n=2000, pair="BBBUSDT") for m in (0, 1)]
    for day in flat:
        day.trades["price"] = 100 * STEP  # 1.00, so the quote amount is the quantity
        day.trades["quote"] = day.trades["qty"]
    for every in (short, flat, [*short, *flat]):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            models = detector.fit_folds(every, _clean(every), seeds=[0], max_rows=2000)
            found = [
                detector.score_folds(every, models, _every(every)),
                _forest_scores(every, max_rows=2000),
                {_key(d): detector.robust_z(d) for d in every},
            ]
        for scores in found:
            for day in every:
                score = scores[_key(day)]
                assert len(score) == len(day.trades) and np.isfinite(score).all()
                assert len(detector.leads(score, np.ones(len(score), bool))) == 0


def test_a_rank_is_the_share_scored_lower_and_half_of_the_ties():
    raw = np.array([[5.0, 1, 2, 2, 9], [0, 0, 0, 0, 1]])
    first = np.array([3, 0.5, 2, 2, 3.5]) / 4  # among the last four
    second = np.array([1.5, 1.5, 1.5, 1.5, 3.5]) / 4  # three ties, or one with itself
    among = np.array([1, 2, 3, 4])
    assert detector.mean_rank(raw[:1], among).tolist() == first.tolist()
    assert detector.mean_rank(raw, among).tolist() == ((first + second) / 2).tolist()
    every = np.array([3.5, 0.5, 2, 2, 4.5]) / 5
    assert detector.mean_rank(raw[:1], slice(None)).tolist() == every.tolist()


def test_only_the_rows_asked_for_are_scored_and_ranked(days):
    class Booster:
        def predict(self, x):
            return x[:, 0].astype(float)  # the price 8 trades before

    fake = {days[0].day: [detector.Model(Booster(), {})]}
    x, _ = windows.features(windows.take(days[0].trades, np.arange(3000)), STEP)
    rows, key = np.array([5, 900, 17]), _key(days[0])
    scores = detector.score_folds(days[:1], fake, {key: rows})[key]
    assert np.isnan(np.delete(scores, rows)).all()
    assert list(scores[rows]) == pytest.approx(
        list((pd.Series(x[rows, 0]).rank() - 0.5) / 3)
    )
    none = detector.score_folds(days[:1], fake, {key: np.arange(0)})[key]
    assert np.isnan(none).all() and len(none) == 3000


def test_scores_are_ranks_averaged_over_seeds(days, models):
    key = _key(days[0])
    rows = _every(days)
    both = detector.score_folds(days, models, rows)[key]
    one = [
        detector.score_folds(days, {d: [m[i]] for d, m in models.items()}, rows)[key]
        for i in range(2)
    ]
    assert np.array_equal(both, (one[0] + one[1]) / 2)
    assert 0 <= both.min() and both.max() <= 1 and both.std() > 0.2


def test_chunks_give_the_same_scores_and_features_are_computed_once(
    days, models, monkeypatch
):
    whole = detector.score_folds(days, models, _every(days))
    taken = _record_take(monkeypatch)
    monkeypatch.setattr(detector, "CHUNK", 1000)
    parts = detector.score_folds(days, models, _every(days))
    # 3,000, 3,100 and 3,200 rows in chunks, each taken once for both seeds.
    assert [len(rows) for _, rows in taken] == (
        [1000] * 3 + [1000] * 3 + [100] + [1000] * 3 + [200]
    )
    for key in whole:
        assert np.array_equal(whole[key], parts[key])


def test_same_seed_same_scores(days, monkeypatch):
    clean = _clean(days[:2])

    def run(threads, seed=0):
        monkeypatch.setitem(detector.PARAMS, "num_threads", threads)
        model = detector.fit(days[:2], seed, clean, max_rows=SMALL)
        x, _ = windows.features(windows.take(days[2].trades, np.arange(3200)), STEP)
        return model.booster.predict(x)

    # LightGBM needs both to promise the same trees on any number of threads; a
    # small run would not show their loss.
    assert detector.PARAMS["deterministic"] and detector.PARAMS["force_row_wise"]
    first = run(1)
    assert np.array_equal(first, run(4))
    assert not np.array_equal(first, run(1, seed=1))
    iso = [_forest_scores(days) for _ in range(2)]
    for key in iso[0]:
        assert np.array_equal(iso[0][key], iso[1][key])


def test_budget():
    scores = np.random.default_rng(0).permutation(100_000) / 100_000
    found = detector.leads(scores, np.ones(100_000, bool))
    assert len(found) == 10
    assert scores[found].tolist() == sorted(scores, reverse=True)[:10]


def test_leads_are_eligible_scored_and_never_over_budget():
    scores = np.arange(100.0)
    scores[99] = np.nan
    eligible = np.ones(100, bool)
    eligible[98] = False
    assert detector.leads(scores, eligible, 0.02).tolist() == [97]  # 1.96 rows
    assert detector.leads(scores, eligible, 0.05).tolist() == [97, 96, 95, 94]
    ties = np.array([5.0, 3, 3, 3, 1, 0, 0, 0, 0, 0])
    every = np.ones(10, bool)
    assert detector.leads(ties, every, 0.3).tolist() == [0]
    assert detector.leads(ties, every, 0.4).tolist() == [0, 1, 2, 3]
    assert detector.leads(np.ones(100_000), np.ones(100_000, bool)).tolist() == []


def _prices(prices):
    return PairDay("A", "2026-07-01", pd.DataFrame({"price": prices}), None, None)


def test_robust_z():
    changes = np.array([1, -1, 2, -2, 0, 10])
    prices = 1000 + np.concatenate(([0], changes)).cumsum()
    middle = np.median(changes)
    mad = np.median(np.abs(changes - middle))
    got = detector.robust_z(_prices(prices))
    assert got == pytest.approx(
        np.concatenate(([0], np.abs(changes - middle) / (1.4826 * mad)))
    )
    mostly_flat = detector.robust_z(_prices(np.array([5, 5, 5, 5, 5, 9])))
    assert mostly_flat == pytest.approx([0, 0, 0, 0, 0, 4 / (1.2533 * 0.8)])
    assert detector.robust_z(_prices(np.full(5, 7))).tolist() == [0] * 5
    assert detector.robust_z(_prices(np.array([7]))).tolist() == [0]


def test_isolation_is_out_of_fold(days, monkeypatch):
    clean = _clean(days)
    taken = _record_take(monkeypatch)
    forests = detector.fit_forests(days, [0, 1], clean, max_rows=600)
    by_day = {id(d.trades): d.day for d in days}
    calls = [(by_day[id(trades)], len(chosen)) for trades, chosen in taken]
    # For each held-out day and seed, 300 rows of each of the two other days.
    assert calls == [
        (d.day, 300) for held in days for _ in range(2) for d in days if d is not held
    ]
    assert [(held, len(fold)) for held, fold in forests.items()] == [
        (d.day, 2) for d in days
    ]


def test_isolation_ranks_far_prices_high(days):
    """A score turned upside down would give these rows a low mean."""
    rows = np.arange(150, 3150, 150)
    price = days[2].trades["price"].to_numpy().copy()
    price[rows] += 500 * STEP
    moved = [*days[:2], _repriced(days[2], price)]
    scores = _forest_scores(moved)[_key(days[2])]
    assert len(rows) == 20 and scores[rows].mean() > 0.7


# what a plain audit needs


def test_plain_audit_needs_neither_learning_library(tmp_path):
    for name in ("lightgbm", "sklearn"):
        (tmp_path / "block").mkdir(exist_ok=True)
        (tmp_path / "block" / f"{name}.py").write_text(f"raise ImportError('{name}')\n")
    make_day(tmp_path / "data")
    source = Path(__file__).resolve().parents[1] / "src"
    path = os.pathsep.join([str(tmp_path / "block"), str(source)])
    run = subprocess.run(
        [sys.executable, "-m", "tickaudit.cli", "audit", str(tmp_path / "data"),
         "--out", str(tmp_path / "out")],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "Error" not in run.stderr
