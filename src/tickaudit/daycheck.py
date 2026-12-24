"""The day check: can a small classifier tell one day of a pair from its other days?

It sees only what happened in each minute. A high score says that the day differs, and
markets differ between days too.
"""

import lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tickaudit.days import PairDay
from tickaudit.rules import infer_step
from tickaudit.units import SCALE

FOLDS = 5
TREES = 100
# A score over fewer pairs of minutes than this can come out at 0 or 1 by chance.
MIN_PAIRS = 1000
PARAMS = {
    "objective": "binary",
    "num_leaves": 15,
    "learning_rate": 0.05,
    "deterministic": True,
    "force_row_wise": True,
    "seed": 0,
    "verbose": -1,
}
_HALF_HOURS = 48


def minutes(day: PairDay, step: int | None = None) -> pd.DataFrame:
    """One row for each minute of the day with trades, indexed from 0 at midnight.

    Prices are counted in `step`, which is the day's own where none is given. The
    column names are shown to people.
    """
    trades = day.trades
    price = trades["price"].to_numpy()
    step = step or infer_step(price) or 1
    qty = trades["qty"].to_numpy()
    size = qty / SCALE
    rows = pd.DataFrame(
        {
            "minute": trades["us"].to_numpy() // 60_000_000 % 1440,
            "price": price,
            "log": np.log(np.maximum(qty, 1) / SCALE),
            "size": size,
            "bought": np.where(trades["maker"], 0.0, size),  # the buyer took
            "repeated": trades["us"].duplicated().to_numpy(),
            "whole": qty % SCALE == 0,
        }
    ).groupby("minute")
    bought = rows["bought"].sum() / rows["size"].sum()
    return pd.DataFrame(
        {
            "number of trades": rows.size(),
            "median log size": rows["log"].median(),
            "spread of log sizes": rows["log"].std(ddof=0),
            "share of volume bought by the taker": bought,
            "price range, steps": (rows["price"].max() - rows["price"].min()) / step,
            "share of repeated times": rows["repeated"].mean(),
            "share of whole-number sizes": rows["whole"].mean(),
        }
    )


def _compare(mine: pd.DataFrame, others: list[pd.DataFrame]) -> tuple[float, str, str]:
    """(AUC, top features, "") for one day against the others, or (NaN, "", why not).

    Whole half-hours are held out, the same one of every day together, so that neither
    neighbouring minutes nor the time of day can help. The AUC is the share of pairs of
    minutes, one of the day and one of another, in which the day's scores higher. Both
    are from one fold, so from one model: scores of two models do not compare.
    """
    if not others:
        return np.nan, "", "the pair has no other day here"
    present = np.unique(mine.index // 30)
    if len(present) < 2:
        return np.nan, "", "its trades fall in fewer than two half-hours"
    # Dealt in turn over the half-hours the day has, so it is never all in one fold.
    fold_of = np.arange(_HALF_HOURS) % FOLDS
    fold_of[present] = np.arange(len(present)) % FOLDS
    table = pd.concat([mine, *others])
    x = table.to_numpy(np.float64)
    fold = fold_of[table.index // 30]
    label = np.arange(len(table)) < len(mine)
    won, pairs, gain = 0.0, 0, 0
    for held in np.unique(fold):
        train = fold != held
        if label[train].all():
            return np.nan, "", "the pair's other days have trades in too few half-hours"
        data = lightgbm.Dataset(x[train], label[train], free_raw_data=False)
        booster = lightgbm.train(PARAMS, data, num_boost_round=TREES)
        inside = label[~train]
        if n := int(inside.sum()) * int((~inside).sum()):
            won += n * roc_auc_score(inside, booster.predict(x[~train]))
            pairs += n
        gain = gain + booster.feature_importance("gain")
    if pairs < MIN_PAIRS:
        return np.nan, "", "there are too few minutes to compare"
    largest = np.argsort(-gain, kind="stable")[:3]
    top = "; ".join(table.columns[i] for i in largest if gain[i] > 0)
    return won / pairs, top, ""


def day_scores(days: list[PairDay]) -> pd.DataFrame:
    """For each pair-day, how well it is told from the pair's other days.

    Columns: pair, day, auc, top_features. Where there is no score, auc is NaN and
    `attrs["why"]` holds the reason by (pair, day).
    """
    found, why = [], {}
    for pair in sorted({day.pair for day in days}):
        own = sorted((day for day in days if day.pair == pair), key=lambda d: d.day)
        steps = [infer_step(day.trades["price"].to_numpy()) for day in own]
        step = min(filter(None, steps), default=1)
        tables = [minutes(day, step) for day in own]
        for i, day in enumerate(own):
            auc, top, reason = _compare(tables[i], tables[:i] + tables[i + 1 :])
            found.append((pair, day.day, auc, top))
            if reason:
                why[pair, day.day] = reason
    out = pd.DataFrame(found, columns=["pair", "day", "auc", "top_features"])
    out.attrs["why"] = why
    return out
