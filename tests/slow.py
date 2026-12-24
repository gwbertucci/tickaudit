"""A slow second way of ranking scores, for the tests that count the benchmark again."""

from bisect import bisect_left, bisect_right

import numpy as np

from tickaudit import windows


def ranks(day, step, scorers, rows, among):
    """For each of `rows`, the share of the rows `among` that a scorer puts lower, ties
    counting half, averaged over the scorers. NaN for the other rows of the day.
    """

    def scored(scorer, some):
        return scorer(windows.features(windows.take(day.trades, some), step)[0]).tolist()

    total = [0.0] * len(rows)
    for scorer in scorers:
        ordered = sorted(scored(scorer, among))
        for i, score in enumerate(scored(scorer, rows)):
            both = bisect_left(ordered, score) + bisect_right(ordered, score)
            total[i] += both / (2 * len(ordered))
    out = np.full(len(day.trades), np.nan)
    out[rows] = [share / len(scorers) for share in total]
    return out
