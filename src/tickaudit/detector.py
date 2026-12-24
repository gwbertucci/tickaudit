"""The learned detector and its two baselines. What they give are leads.

The detector learns what a damaged trade looks like from random edits to rows that no
single-file rule flags, and scores each calendar day with models that did not see it.
A score is a row's rank among rows of its own day, from 0 to 1.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import lightgbm
import numpy as np
from sklearn.ensemble import IsolationForest

from tickaudit import windows
from tickaudit.days import PairDay
from tickaudit.rules import SINGLE, flagged_rows, infer_step

PARAMS = {
    "objective": "binary",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "deterministic": True,  # with the next, the same trees on any number of threads
    "force_row_wise": True,
    "verbose": -1,
}
TREES = 200
CHUNK = 500_000  # rows whose features are held at once while scoring
_NOTHING = "no row that passes the rules is left to learn from"


@dataclass
class Model:
    booster: lightgbm.Booster
    steps: dict[str, int]  # by pair, where a training day of the pair had a step


def clean_rows(day: PairDay) -> np.ndarray:
    """Which rows no single-file rule flags: the ones presumed to be undamaged."""
    results = [rule(day) for rule in SINGLE.values()]
    return ~flagged_rows(results, len(day.trades))


def _key(day: PairDay) -> tuple[str, str]:
    return day.pair, day.day


def _own_step(day: PairDay) -> int | None:
    return infer_step(day.trades["price"].to_numpy())


def _training_steps(days: list[PairDay]) -> dict[str, int]:
    """Each pair's commonest step, the coarser of two as common. A day whose prices
    show no step, or a wrong one, is then outvoted rather than deciding for the pair.
    """
    counts = {}
    for day in days:
        step = _own_step(day)
        if step:
            counts.setdefault(day.pair, Counter())[step] += 1
    return {pair: max(n, key=lambda step: (n[step], step)) for pair, n in counts.items()}


def price_step(steps: dict[str, int], day: PairDay) -> int:
    """The step to read a day with: the coarser of its pair's from training and its
    own, one unit if neither exists. A day on a coarser tick than its pair's would
    else show every ordinary move as a large one.
    """
    return max(steps.get(day.pair) or 1, _own_step(day) or 1)


def _draw(rows: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Up to `n` of the rows, in random order."""
    return rng.choice(rows, min(n, len(rows)), replace=False)


def examples(
    trades, rows: np.ndarray, n: int, step: int, rng, allowed=windows.EDITS
) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of `n` of these rows: half edited (label 1), half not.

    Both halves come from one random draw and go through the same code, so nothing but
    the edit tells them apart.
    """
    win = windows.take(trades, _draw(rows, n, rng))
    half = len(win) // 2
    edited, used = windows.edit(win[:half], step, rng, allowed)
    edited = edited[np.array([bool(pairs) for pairs in used], bool)]
    x, _ = windows.features(np.concatenate([edited, win[half:]]), step)
    label = np.zeros(len(x))
    label[: len(edited)] = 1
    return x, label


def fit(
    days: list[PairDay], seed: int, allowed=windows.EDITS, max_rows=200_000, clean=None
) -> Model:
    """A model trained on as many rows from every pair-day, so none decides alone.

    `clean` holds `clean_rows` of each (pair, day), where the caller has them already.
    """
    days = sorted(days, key=_key)  # the order given must not change the draw
    steps = _training_steps(days)
    rng = np.random.default_rng(seed)
    parts = []
    for day in days:
        mask = clean_rows(day) if clean is None else clean[_key(day)]
        parts.append(
            examples(
                day.trades, np.flatnonzero(mask), max_rows // len(days),
                price_step(steps, day), rng, allowed,
            )
        )
    x = np.concatenate([x for x, _ in parts])
    label = np.concatenate([label for _, label in parts])
    if not len(label):
        raise ValueError(_NOTHING)
    if not label.any() or label.all():
        raise ValueError("too few rows that pass the rules to learn from")
    params = {**PARAMS, "seed": seed}
    booster = lightgbm.train(params, lightgbm.Dataset(x, label), num_boost_round=TREES)
    return Model(booster, steps)


def _folds(days: list[PairDay]) -> list[tuple[str, list[PairDay]]]:
    """Each calendar day with the pair-days of all the other ones."""
    calendar = sorted({day.day for day in days})
    if len(calendar) < 2:
        raise ValueError(
            "learning needs at least two calendar days, so that no day is scored by "
            f"a model that saw it; got {len(calendar)}"
        )
    return [(held, [d for d in days if d.day != held]) for held in calendar]


def fit_folds(
    days, seeds=windows.SEEDS, allowed=windows.EDITS, max_rows=200_000, clean=None
) -> dict[str, list[Model]]:
    """By held-out calendar day, one model per seed trained on the other days."""
    folds = _folds(days)
    if clean is None:
        clean = {_key(day): clean_rows(day) for day in days}
    return {
        held: [fit(others, seed, allowed, max_rows, clean) for seed in seeds]
        for held, others in folds
    }


def raw_scores(
    day: PairDay, step: int, scorers: list[Callable], rows: np.ndarray
) -> np.ndarray:
    """What each scorer says of each of `rows`, one line per scorer. A day's features
    are made once, `CHUNK` rows at a time, and every scorer reads them.

    A scorer takes features and returns a number per row, higher for stranger rows.
    """
    raw = np.empty((len(scorers), len(rows)))
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start : start + CHUNK]
        x, _ = windows.features(windows.take(day.trades, chunk), step)
        for i, scorer in enumerate(scorers):
            raw[i, start : start + len(chunk)] = scorer(x)
    return raw


def mean_rank(raw: np.ndarray, mine, among: np.ndarray) -> np.ndarray:
    """For each column `mine` of `raw`, the share of the columns `among` scored lower,
    ties counting half, averaged over the lines.
    """
    total = 0
    for scores in raw:
        ordered = np.sort(scores[among])
        lower = np.searchsorted(ordered, scores[mine], "left")
        lower_or_tied = np.searchsorted(ordered, scores[mine], "right")
        total = total + (lower + lower_or_tied) / (2 * len(ordered))
    return total / len(raw)


def _ranks(
    day: PairDay, step: int, scorers: list[Callable], rows=None, reference=None
) -> np.ndarray:
    """For each of `rows`, its `mean_rank` among the `reference` rows. NaN for the
    other rows of the day.
    """
    n = len(day.trades)
    rows = np.arange(n) if rows is None else np.asarray(rows, int)
    reference = rows if reference is None else np.asarray(reference, int)
    out = np.full(n, np.nan)
    if not len(rows) or not len(reference):
        return out
    needed = np.union1d(rows, reference)
    out[rows] = mean_rank(
        raw_scores(day, step, scorers, needed),
        np.searchsorted(needed, rows),
        np.searchsorted(needed, reference),
    )
    return out


def score_folds(
    days,
    seeds=windows.SEEDS,
    allowed=windows.EDITS,
    rows=None,
    reference=None,
    models=None,
) -> dict[tuple[str, str], np.ndarray]:
    """Scores from 0 to 1 for each pair-day, from models that did not see its day.

    `rows` and `reference` give row positions for each (pair, day): the rows to score
    (NaN elsewhere) and the rows a score is ranked against (default: those scored).
    With `models`, from `fit_folds`, nothing is fitted and `seeds` and `allowed` are
    not used.
    """
    if models is None:
        models = fit_folds(days, seeds, allowed)
    out = {}
    for day in days:
        key = _key(day)
        fold = models[day.day]
        out[key] = _ranks(
            day,
            price_step(fold[0].steps, day),  # a fold's models share their days
            [model.booster.predict for model in fold],
            None if rows is None else rows[key],
            None if reference is None else reference[key],
        )
    return out


def _forests(others, seeds, max_rows, clean) -> tuple[dict, list[IsolationForest]]:
    """The price steps of these days and one isolation forest per seed, fitted on as
    many of their unedited rows that pass the rules as the detector draws.
    """
    others = sorted(others, key=_key)
    steps = _training_steps(others)
    forests = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        parts = []
        for day in others:
            sound = np.flatnonzero(clean[_key(day)])
            win = windows.take(day.trades, _draw(sound, max_rows // len(others), rng))
            parts.append(windows.features(win, price_step(steps, day))[0])
        x = np.concatenate(parts)
        if not len(x):
            raise ValueError(_NOTHING)
        forests.append(IsolationForest(random_state=seed).fit(x))
    return steps, forests


def fit_forests(days, seeds, clean, max_rows=200_000) -> dict[str, tuple]:
    """By held-out calendar day, what `_forests` makes of the other days."""
    return {
        held: _forests(others, seeds, max_rows, clean) for held, others in _folds(days)
    }


def forest_scorer(forest: IsolationForest) -> Callable:
    return lambda x: -forest.score_samples(x)


def isolation(
    days, seed: int, rows=None, reference=None, max_rows=200_000
) -> dict[tuple[str, str], np.ndarray]:
    """An isolation forest on the detector's features, out of fold and ranked alike."""
    folds = _folds(days)
    clean = {_key(day): clean_rows(day) for day in days}
    out = {}
    for held, others in folds:
        steps, (forest,) = _forests(others, [seed], max_rows, clean)
        for day in days:
            if day.day == held:
                key = _key(day)
                out[key] = _ranks(
                    day,
                    price_step(steps, day),
                    [forest_scorer(forest)],
                    None if rows is None else rows[key],
                    None if reference is None else reference[key],
                )
    return out


def robust_z(day: PairDay) -> np.ndarray:
    """How far each price change lies from the day's median change, in robust standard
    deviations. The first trade, which has no change, gets zero.
    """
    out = np.zeros(len(day.trades))
    change = np.diff(day.trades["price"].to_numpy()).astype(np.float64)
    if not len(change):
        return out
    distance = np.abs(change - np.median(change))
    # Over half of trades do not move the price, which makes the median distance zero.
    scale = 1.4826 * np.median(distance) or 1.2533 * distance.mean()
    if scale:
        out[1:] = distance / scale
    return out


def leads(scores: np.ndarray, eligible: np.ndarray, budget=1e-4) -> np.ndarray:
    """Positions of the highest-scoring eligible rows, highest first.

    At most `budget` of the eligible rows that have a score. A group of equal scores
    that does not fit whole is left out, so ties never overspend.
    """
    rows = np.flatnonzero(eligible & ~np.isnan(scores))
    rows = rows[np.argsort(-scores[rows], kind="stable")]
    most = int(budget * len(rows) + 1e-9)  # the margin is for 0.29 * 100
    if most < len(rows):
        rows = rows[scores[rows] > scores[rows[most]]]
    return rows
