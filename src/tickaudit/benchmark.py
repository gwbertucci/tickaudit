"""The benchmark: faults planted in copies of real days, and how many each method finds.

The ordinary audit and the ordinary learning run on the copies, so what is scored is the
code a user runs. Every scored method is read at the same point: the level that at most
one in 10,000 of a day's untouched rows exceed.
"""

import json
import os
import platform
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from tickaudit import audit, faults, fetch, windows
from tickaudit.crossfile import CROSS
from tickaudit.days import _find
from tickaudit.rules import SINGLE, _number, infer_step

FILES = ("benchmark.md", "benchmark.json")
REFIT_SEEDS = range(2)
SAMPLE = 500_000  # the most reference rows of a pair-day for the refits
_REFERENCE_SLACK = 8  # rows this close to a fault are not untouched
_CAUGHT_SLACK = 1  # a fault is caught on one of its rows or the row beside
_Z = 1.959964  # for a 95% interval

# The table's columns that hold a catch rate, in order, with their headings.
_COLUMNS = {
    "rules_single": "Single-file rules",
    "detector": "Detector",
    "detector_two_seeds": "Detector, two seeds",
    "detector_unseen": "Detector, kind unseen",
    "rules_and_detector": "Single-file rules plus detector",
    "robust_z": "Robust z-score",
    "isolation_forest": "Isolation forest",
    "rules_cross": "Cross-file rules",
}
_SPREAD = "Lowest to highest single seed"  # stands after the unseen column

WORDS = {
    "price_offset": "one price moved 3 to 20 price steps",
    "price_nudge": "one price moved one price step",
    "price_scale": "one price ten times too high or too low",
    "price_coarse": "20 prices rounded ten times coarser",
    "price_special": "one price set to 0, 99999.99 or 0.01",
    "qty_scale": "one quantity 10, 100 or 1,000 times too large",
    "qty_zero": "one quantity set to zero",
    "side_flip": "buyer and seller sides exchanged on one trade",
    "price_qty_swap": "price and quantity exchanged on one trade",
    "quote_wrong": "one quote amount 1% too high",
    "stale_price": "20 trades held at one price",
    "interpolated": "20 prices replaced by a straight line",
    "foreign_rows": "20 prices and quantities taken from another pair",
    "time_shift": "50 times moved two seconds later",
    "time_copied": "50 trades given one time",
    "replay": "20 trades repeating those 200 rows earlier",
    "deleted": "20 trades removed",
    "duplicated": "one trade written twice",
}


def absent(root: Path, pairs=fetch.PAIRS, days=fetch.BENCHMARK_DAYS) -> list[str]:
    """The files of these pair-days that are not under `root`, as `fetch` names them."""
    missing = []
    for path in fetch.paths(pairs, days):
        if _find((Path(root) / path).with_suffix("")) is None:
            missing.append(path)
    return missing


def _zone(truth: pd.DataFrame, n: int, slack: int) -> np.ndarray:
    """Which of a pair-day's `n` rows lie within `slack` rows of one of its faults."""
    zone = np.zeros(n, bool)
    for first, last in zip(truth["first_row"], truth["last_row"]):
        zone[max(first - slack, 0) : last + slack + 1] = True
    return zone


def caught(truth: pd.DataFrame, rows_by_day: dict, slack=_CAUGHT_SLACK) -> pd.Series:
    """For each fault, whether a flagged or lead row lies within its span, widened by
    `slack` rows on each side. `rows_by_day` holds such rows by (pair, day).
    """
    found = []
    for pair, day, first, last in zip(
        truth["pair"], truth["day"], truth["first_row"], truth["last_row"]
    ):
        rows = np.asarray(rows_by_day.get((pair, day), []), int)
        found.append(bool(((rows >= first - slack) & (rows <= last + slack)).any()))
    return pd.Series(found, index=truth.index, dtype=bool)


def false_alarms(
    truth: pd.DataFrame, rows_by_day: dict, n_rows: dict, slack=_REFERENCE_SLACK
) -> float:
    """Flagged rows further than `slack` from any fault, per 10,000 rows outside those
    zones. `n_rows` holds the rows of every pair-day counted, by (pair, day).
    """
    alarms = outside = 0
    for (pair, day), n in n_rows.items():
        zone = _zone(truth[(truth["pair"] == pair) & (truth["day"] == day)], n, slack)
        rows = np.asarray(rows_by_day.get((pair, day), []), int)
        alarms += int(np.count_nonzero(~zone[rows]))
        outside += n - int(zone.sum())
    return 1e4 * alarms / outside


def level(reference: np.ndarray) -> float:
    """The score that at most floor(n / 10,000) of these n scores exceed."""
    n = len(reference)
    if not n:
        raise ValueError("a pair-day has no untouched row that passes the rules")
    at = n - n // 10_000 - 1
    return np.partition(reference, at)[at]


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of k in n."""
    share = k / n
    middle = share + _Z**2 / (2 * n)
    half = _Z * np.sqrt(share * (1 - share) / n + _Z**2 / (4 * n**2))
    scale = 1 + _Z**2 / n
    return float(max(middle - half, 0) / scale), float(min(middle + half, scale) / scale)


def _rows(truth: pd.DataFrame, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of a pair-day to score, and among them the reference: the untouched
    rows that pass the single-file rules. The others are each fault's rows and the row
    on either side.
    """
    reference = clean & ~_zone(truth, len(clean), _REFERENCE_SLACK)
    needed = reference | _zone(truth, len(clean), _CAUGHT_SLACK)
    return np.flatnonzero(needed), np.flatnonzero(reference)


def _sample(reference: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if len(reference) <= SAMPLE:
        return reference
    return np.sort(rng.choice(reference, SAMPLE, replace=False))


def _judge(
    scores: np.ndarray, needed: np.ndarray, reference: np.ndarray, truth: pd.DataFrame
) -> tuple[np.ndarray, int]:
    """Which faults of a pair-day are caught at the level of the `reference` rows, and
    how many of those rows lie above it. `scores` are those of the rows `needed`.
    """
    of_reference = scores[np.searchsorted(needed, reference)]
    line = level(of_reference)
    key = truth["pair"].iloc[0], truth["day"].iloc[0]
    hit = caught(truth, {key: needed[scores > line]})
    return hit.to_numpy(), int(np.count_nonzero(of_reference > line))


def refit_sets() -> list[frozenset]:
    """Each distinct set of generic edits that can reproduce a kind, once."""
    sets = [kind.reproduced_by for kind in faults.KINDS.values()]
    return list(dict.fromkeys(filter(None, sets)))


def _seed(i: int) -> str:
    return f"seed{i}"


def _score_day(day, truth, fitted, refits, forests, rng) -> dict:
    """By method, (which of the day's faults it catches, reference rows above its
    level, reference rows). The day's features are made once and every model reads them.
    """
    from tickaudit import detector

    needed, reference = _rows(truth, fitted.clean[day.pair, day.day])
    sample = _sample(reference, rng)
    full = fitted.models[day.day]
    boosters = full + [m for models in refits.values() for m in models[day.day]]
    scorers = [model.booster.predict for model in boosters]
    scorers += [detector.forest_scorer(forest) for forest in forests[day.day]]
    step = detector.price_step(full[0].steps, day)
    raw = detector.raw_scores(day, step, scorers, needed)

    out = {}

    def judge(name, lines, among):
        ranks = detector.mean_rank(raw[lines], np.searchsorted(needed, among))
        out[name] = (*_judge(ranks, needed, among, truth), len(among))

    judge("detector", slice(0, len(full)), reference)
    for i, _ in enumerate(full):
        judge(_seed(i), slice(i, i + 1), reference)
    judge("two_seeds", slice(0, len(REFIT_SEEDS)), sample)
    at = len(full)
    for removed, models in refits.items():
        judge(removed, slice(at, at + len(models[day.day])), sample)
        at += len(models[day.day])
    judge("isolation_forest", slice(at, None), reference)
    z = detector.robust_z(day)[needed]
    out["robust_z"] = (*_judge(z, needed, reference, truth), len(reference))
    return out


def _cell(hit: np.ndarray) -> dict:
    k, n = int(np.count_nonzero(hit)), len(hit)
    return {"caught": k, "planted": n, "rate": k / n, "interval": list(wilson(k, n))}


def _table(truth: pd.DataFrame, hits: dict) -> tuple[dict, dict]:
    """The catch rates by kind, and by pair and kind. `hits` holds, by method, which
    faults of `truth` it catches.
    """
    kinds, by_pair = {}, {}
    pairs = sorted(truth["pair"].unique())
    for name, kind in faults.KINDS.items():
        of_kind = (truth["kind"] == name).to_numpy()
        removed = kind.reproduced_by
        columns = {
            column: hits[column]
            for column in ("rules_single", "detector", "robust_z", "isolation_forest")
        }
        columns["detector_two_seeds"] = hits["two_seeds"]
        columns["detector_unseen"] = hits[removed or "two_seeds"]
        columns["rules_and_detector"] = hits["rules_single"] | hits["detector"]
        columns["rules_cross"] = hits["rules_cross"]
        seeds = [_cell(hits[_seed(i)][of_kind])["rate"] for i in windows.SEEDS]
        kinds[name] = {
            "words": WORDS[name],
            "removed_edits": sorted(map(list, removed)),
            "unseen_reuses_full_model": not removed,
            "columns": {c: _cell(columns[c][of_kind]) for c in _COLUMNS},
            "lowest_single_seed": min(seeds),
            "highest_single_seed": max(seeds),
        }
        for pair in pairs:
            mine = of_kind & (truth["pair"] == pair).to_numpy()
            by_pair.setdefault(pair, {})[name] = {
                c: _cell(columns[c][mine]) for c in _COLUMNS
            }
    return kinds, by_pair


def _rule_rows(audits: list, rules: dict) -> dict:
    """By (pair, day), the rows that a failed rule of `rules` flags. What a rule only
    lists is not caught.
    """
    out = {}
    for found in audits:
        flagged = np.zeros(found.rows, bool)
        for result in found.results:
            if result.rule not in rules or result.status != "fail":
                continue
            if found.spans[result.rule] > audit.MAX_SPANS:
                raise ValueError(
                    f"{found.pair} {found.day}: {result.rule} has more than "
                    f"{audit.MAX_SPANS} spans, so what it flags cannot be counted"
                )
            for first, last in zip(result.spans["first_row"], result.spans["last_row"]):
                flagged[first : last + 1] = True
        out[found.pair, found.day] = np.flatnonzero(flagged)
    return out


def _audited(root: Path, pairs, days) -> list:
    audits = audit.audit_folder(root, pairs, days)
    for found in audits:
        if found.error is not None:
            raise ValueError(f"{found.pair} {found.day}: {found.error}")
    return audits


def _short_blocks(truth: pd.DataFrame, copies: dict, originals: dict) -> dict:
    """For the two kinds that may change few rows of their block, how many of their
    faults change two rows or fewer. `copies` and `originals` hold the trades with the
    faults and without, by (pair, day); rows are matched by trade id.
    """
    before = {
        key: trades.drop_duplicates("id").set_index("id")["price"]
        for key, trades in originals.items()
    }
    out = {}
    for name in ("interpolated", "stale_price"):
        mine = truth[truth["kind"] == name]
        short = 0
        for pair, day, first, last in zip(
            mine["pair"], mine["day"], mine["first_row"], mine["last_row"]
        ):
            block = copies[pair, day].iloc[first : last + 1]
            was = before[pair, day].loc[block["id"]].to_numpy()
            short += np.count_nonzero(block["price"].to_numpy() != was) <= 2
        out[name] = {"short": int(short), "planted": len(mine)}
    return out


def _day_check(days: list, seed: int) -> list[dict]:
    """The day scores of the untouched pair-days, and for each pair the score of one of
    its days with quantities and quote amounts multiplied by 1,000.
    """
    from tickaudit import daycheck

    chosen = {}
    for pair in sorted({day.pair for day in days}):
        own = sorted(day.day for day in days if day.pair == pair)
        chosen[pair] = own[seed % len(own)]

    def changed(day):
        if day.day != chosen[day.pair]:
            return day
        columns = day.trades[["qty", "quote"]]
        if columns.max().max() >= 2**63 // 1000:
            raise ValueError(f"{day.pair} {day.day}: too large to multiply by 1,000")
        return replace(day, trades=day.trades.assign(**(columns * 1000)))

    found = []
    for is_changed, given in ((False, days), (True, [changed(day) for day in days])):
        scores = daycheck.day_scores(given)
        why = scores.attrs["why"]
        for pair, day, auc, top in scores.itertuples(index=False):
            if is_changed and day != chosen[pair]:
                continue
            found.append(
                {
                    "pair": pair,
                    "day": day,
                    "changed": is_changed,
                    "auc": None if np.isnan(auc) else float(auc),
                    "top_features": top,
                    "why": why.get((pair, day), ""),
                }
            )
    return sorted(found, key=lambda r: (r["pair"], r["day"], r["changed"]))


def _steps(originals: dict, copies: dict) -> list[dict]:
    """The price and quantity steps inferred from each pair-day, without the faults and
    with them, in units of 1e-8.
    """
    found = []
    for (pair, day), copy in copies.items():
        step = {"pair": pair, "day": day}
        said = []
        for column, name in (("price", "price"), ("qty", "quantity")):
            was = infer_step(originals[pair, day][column].to_numpy())
            now = infer_step(copy[column].to_numpy())
            step[f"original_{name}_step"], step[f"{name}_step"] = was, now
            said.append(
                f"{name} step {_number(now) if now else 'unknown'} "
                f"(original {_number(was) if was else 'unknown'})"
            )
        _say(f"  {pair} {day}: {', '.join(said)}")
        found.append(step)
    return found


def _leads_line(truth: pd.DataFrame, leads: pd.DataFrame, n_rows: dict) -> dict:
    """What the leads file holds of the planted faults, and how many of its leads are
    away from all of them. `n_rows` holds the rows of every pair-day, by (pair, day).
    """
    by_day = {
        key: group["row"].to_numpy() for key, group in leads.groupby(["pair", "day"])
    }
    away = most = 0
    for key, n in n_rows.items():
        mine = truth[(truth["pair"] == key[0]) & (truth["day"] == key[1])]
        rows = np.asarray(by_day.get(key, []), int)
        away += int(np.count_nonzero(~_zone(mine, n, _REFERENCE_SLACK)[rows]))
        most += min(len(rows), len(mine))
    held = int(caught(truth, by_day).sum())
    return {
        "leads": len(leads),
        "away_from_faults": away,
        "faults": len(truth),
        "held": held,
        "share": held / len(truth),
        "most": most,
        "most_share": most / len(truth),
    }


def _alarm_columns(rules: dict, learned: dict) -> dict:
    """The false alarms under each column of the table. `rules` holds those of the two
    sets of rules, `learned` those of each method that has a level.
    """
    refit_alarms = [learned[removed] for removed in refit_sets()]
    seed_alarms = [learned[_seed(i)] for i in windows.SEEDS]
    return {
        "rules_single": rules["rules_single"],
        "detector": learned["detector"],
        "detector_two_seeds": learned["two_seeds"],
        "detector_unseen": [min(refit_alarms), max(refit_alarms)],
        "single_seed": [min(seed_alarms), max(seed_alarms)],
        # Disjoint: the reference rows pass the rules.
        "rules_and_detector": rules["rules_single"] + learned["detector"],
        "robust_z": learned["robust_z"],
        "isolation_forest": learned["isolation_forest"],
        "rules_cross": rules["rules_cross"],
    }


def _say(line: str) -> None:
    print(line, flush=True)


def _on_the_copy(
    root, copy: Path, originals: dict, pairs, days, per_kind: int, seed: int
) -> dict:
    """Everything that needs the copy with the faults, which is written into `copy`."""
    from tickaudit import detector

    _say("Planting the faults in a copy")
    try:
        truth = faults.plant(root, copy, pairs, days, per_kind=per_kind, seed=seed)
    except ValueError as error:
        # What plant says about the folder it leaves is of no use: it is removed here.
        cause = error.__cause__ or error
        said = getattr(cause, "strerror", None) or cause
        raise ValueError(f"planting failed: {said}") from None
    _say("Auditing the copy")
    audits = _audited(copy, pairs, days)
    trades = audit.read_days(copy, audits)
    copies = {(day.pair, day.day): day.trades for day in trades}
    steps = _steps(originals, copies)
    short = _short_blocks(truth, copies, originals)
    originals.clear()  # not needed again, and large

    _say(f"Fitting the detector, {len(windows.SEEDS)} seeds")
    fitted = audit.fit_days(trades)
    refits = {}
    for i, removed in enumerate(refit_sets(), 1):
        without = ", ".join(" ".join(edit) for edit in sorted(removed))
        _say(f"Refit {i} of {len(refit_sets())}, without the edits: {without}")
        refits[removed] = detector.fit_folds(
            trades, fitted.clean, seeds=REFIT_SEEDS, allowed=windows.EDITS - removed
        )
    _say("Fitting the isolation forests")
    forests = detector.fit_forests(trades, windows.SEEDS, fitted.clean)

    single = _rule_rows(audits, SINGLE)
    hits = {
        "rules_single": caught(truth, single).to_numpy(),
        "rules_cross": caught(truth, _rule_rows(audits, CROSS)).to_numpy(),
    }
    above, rows = {}, {}
    rng = np.random.default_rng(seed)
    for day in trades:
        _say(f"Scoring {day.pair} {day.day}")
        at = ((truth["pair"] == day.pair) & (truth["day"] == day.day)).to_numpy()
        for name, (hit, alarms, n) in _score_day(
            day, truth[at], fitted, refits, forests, rng
        ).items():
            hits.setdefault(name, np.zeros(len(truth), bool))[at] = hit
            for part in (None, day.pair):  # None: all pairs together
                above[part, name] = above.get((part, name), 0) + alarms
                rows[part, name] = rows.get((part, name), 0) + n

    _say("The leads file")
    leads, _ = audit.learn(copy, audits, eligible=fitted.clean, fitted=fitted)
    n_rows = {(day.pair, day.day): len(day.trades) for day in trades}

    kinds, by_pair = _table(truth, hits)
    learned = {}
    for (part, name), n in rows.items():
        learned.setdefault(part, {})[name] = 1e4 * above[part, name] / n
    return {
        "kinds": kinds,
        "by_pair": by_pair,
        "alarms": learned,
        "reference_rows": rows[None, "detector"],
        "sample_rows": rows[None, "two_seeds"],
        "leads_file": _leads_line(truth, leads, n_rows),
        "steps": steps,
        "short_blocks": short,
    }


def _versions() -> dict:
    import lightgbm
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def run(
    root, out, seed=0, pairs=fetch.PAIRS, days=fetch.BENCHMARK_DAYS, per_kind=10
) -> dict:
    """Plant faults in copies of these pair-days, run the audit and the learning on the
    copies, and write `benchmark.json` and `benchmark.md` into `out`.

    The copy lies in a temporary folder inside `out` and is removed at the end. Raises
    ValueError where a pair-day is absent, cannot be read or cannot be planted in, and
    `audit.Refused` where learning cannot run.
    """
    audit._load_libraries()
    root, out = Path(root), Path(out)
    pairs, days = sorted(set(pairs)), sorted(set(days))
    if missing := absent(root, pairs, days):
        raise ValueError(f"these files are not there: {', '.join(missing)}")

    _say("Auditing the untouched days")
    audits = _audited(root, pairs, days)
    untouched = audit.read_days(root, audits)
    originals = {(day.pair, day.day): day.trades for day in untouched}
    n_rows = {(found.pair, found.day): found.rows for found in audits}
    nothing = pd.DataFrame(columns=["pair", "day", "first_row", "last_row"])
    flagged = {
        "rules_single": _rule_rows(audits, SINGLE),
        "rules_cross": _rule_rows(audits, CROSS),
    }
    rule_alarms = {}
    for part in (None, *pairs):  # None: all pairs together
        of_part = {key: n for key, n in n_rows.items() if part in (None, key[0])}
        rule_alarms[part] = {
            name: false_alarms(nothing, some, of_part) for name, some in flagged.items()
        }
    _say("Day check")
    day_check = _day_check(untouched, seed)
    del untouched

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="faulted-", dir=out) as copy:
        found = _on_the_copy(root, Path(copy), originals, pairs, days, per_kind, seed)

    learned = found.pop("alarms")
    alarms = {
        part: _alarm_columns(rule_alarms[part], learned[part])
        for part in (None, *pairs)
    }
    result = {
        "seed": seed,
        "pairs": pairs,
        "days": days,
        "faults_per_kind_and_pair_day": per_kind,
        "model_seeds": len(windows.SEEDS),
        "refit_seeds": len(REFIT_SEEDS),
        "false_alarms_per_10000": alarms[None],
        "false_alarms_by_pair_per_10000": {pair: alarms[pair] for pair in pairs},
        **found,
        "day_check": day_check,
        "versions": _versions(),
    }
    text = json.dumps(result, indent=1, allow_nan=False) + "\n"
    _write(out, dict(zip(FILES, (_markdown(result), text))))
    return result


def _write(out: Path, texts: dict) -> None:
    """Each text into `out` under its name: all first under temporary names, which then
    take the real ones. A link under a name is replaced, never followed. A failure
    leaves the files that were there, or none of them; no file is left cut.
    """
    parts = {name: out / f"{name}.{os.getpid()}.part" for name in texts}
    replaced = False
    try:
        for name, text in texts.items():
            parts[name].unlink(missing_ok=True)
            with open(parts[name], "x", encoding="utf-8") as file:
                file.write(text)
        for name, part in parts.items():
            os.replace(part, out / name)
            replaced = True
    except BaseException:
        if replaced:  # half a new pair would be worse than none
            for name in texts:
                (out / name).unlink(missing_ok=True)
        raise
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)


def _percent(share: float) -> str:
    return f"{100 * share:.0f}"


def _rate(cell: dict) -> str:
    low, high = cell["interval"]
    return f"{_percent(cell['rate'])} ({_percent(low)}-{_percent(high)})"


def _alarm(value) -> str:
    if isinstance(value, list):
        return f"{value[0]:.2f} to {value[1]:.2f}"
    return f"{value:.2f}"


def _line(cells: list) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


def _ordered(cells: dict, spread: str) -> list:
    """The cells in the order of the columns, the spread after the unseen column."""
    out = []
    for column in _COLUMNS:
        out.append(cells[column])
        if column == "detector_unseen":
            out.append(spread)
    return out


def _step(units) -> str:
    return _number(units) if units else "unknown"


def _changed_steps(steps: list) -> list[str]:
    """The sentence on the pair-days where a step inferred from the copy is not the
    file's own; none where all are.
    """
    changed = [
        f"{step['pair']} {step['day']}: {name} step "
        f"{_step(step[f'original_{name}_step'])}, in the copy {_step(step[f'{name}_step'])}"
        for step in steps
        for name in ("price", "quantity")
        if step[f"original_{name}_step"] != step[f"{name}_step"]
    ]
    if not changed:
        return []
    return [
        "- One rule checks that prices and quantities sit on a fixed step, which it reads "
        "from the file. The planted faults changed that step on these days "
        f"({'; '.join(changed)}). Where the copy's step is finer, so many planted rows "
        "are off the usual step that the rule takes a finer one as normal; an ordinary "
        "file with one such block would not suffer this, so the single-file columns of "
        "the `foreign_rows` row may be too low."
    ]


def _markdown(result: dict) -> str:
    headings = ["Fault", "Planted", *_ordered(_COLUMNS, _SPREAD)]
    table = [_line(headings), _line(["---"] * len(headings))]
    for name, kind in result["kinds"].items():
        cells = {c: _rate(cell) for c, cell in kind["columns"].items()}
        if kind["unseen_reuses_full_model"]:
            cells["detector_unseen"] += " †"
        spread = (
            f"{_percent(kind['lowest_single_seed'])} to "
            f"{_percent(kind['highest_single_seed'])}"
        )
        planted = kind["columns"]["detector"]["planted"]
        table.append(
            _line([f"{kind['words']} (`{name}`)", planted, *_ordered(cells, spread)])
        )
    alarms = result["false_alarms_per_10000"]
    cells = {c: _alarm(alarms[c]) for c in _COLUMNS}
    table.append(
        _line(
            ["False alarms per 10,000 untouched rows", ""]
            + _ordered(cells, _alarm(alarms["single_seed"]))
        )
    )

    short, held = result["short_blocks"], result["leads_file"]
    pairs, days = result["pairs"], result["days"]
    column = [kind["columns"]["detector"] for kind in result["kinds"].values()]
    overall = sum(c["caught"] for c in column) / sum(c["planted"] for c in column)
    text = [
        "## Benchmark: planted faults",
        "",
        f"Faults of {len(result['kinds'])} kinds were planted in copies of the real "
        f"trades of {', '.join(pairs)} on {len(days)} days ({', '.join(days)}), "
        f"{result['faults_per_kind_and_pair_day']} of each kind "
        f"per pair and day, at random places (seed {result['seed']}). Each cell is the "
        "percentage of the planted faults that a method caught, with its 95% interval, "
        "as if the faults were independent. These numbers are for planted faults on "
        "these days, not for unknown errors in other files.",
        "",
        *table,
        "",
        "How to read it:",
        "",
        "- The detector is a model that learns what a damaged trade looks like from "
        "random edits to real rows. What it picks out is a lead: a row to check, not a "
        "proven error. The robust z-score (how unusual a price change is for the day) "
        "and the isolation forest (a standard method for finding outliers) are simple "
        "methods put there for comparison. A price changed on one row gives the z-score "
        "two rows with the same score: the change into the row and the change out of it.",
        "- The rules are exact checks, for example that trade ids rise by one. "
        "Single-file rules need only the trades file. Cross-file rules compare it with "
        "the exchange's own aggregated trades and candles. The faults were planted in "
        "the trades file only, so those two files still hold the truth; bought data "
        "often comes without them.",
        "- The detector, the z-score and the forest give each row a score. Each is read "
        "at the same point: the level that at most one in 10,000 untouched rows of the "
        "same pair and day exceed. Untouched rows are more than "
        f"{_REFERENCE_SLACK} rows from every planted fault and pass the single-file "
        "rules. A fault is caught when one of its rows, or a row right beside it, "
        "scores above that level; a rule catches it when it flags such a row. A false "
        "alarm is an untouched row above the level, or one that a rule flags. Where many "
        "rows share a score, fewer than one in 10,000 lie above the level. "
        "The rules' false alarms are counted on the files without faults. In the "
        "copies, one of the cross-file rules compares whole minutes and names every "
        "trade of a minute whose candle does not fit: it tells which minute is wrong, "
        "not which trade.",
        "- The detector averages the scores of its "
        f"{result['model_seeds']} training seeds. \"Lowest to highest single seed\" "
        "gives the rate of the worst and of the best seed on its own; scores are "
        "averaged, not rates, so the detector's rate can lie outside that range.",
        "- \"Kind unseen\" is the detector trained again without the random edits that "
        f"could reproduce the kind, with {result['refit_seeds']} seeds; \"two seeds\" is "
        "the full detector on the same terms, for comparison. \"Kind unseen\" can come "
        "out higher than the full detector. Both take their level from the same random "
        f"sample of at most {SAMPLE:,} untouched rows per pair and day. † No random "
        "edit reproduces this kind, so this cell is the full detector with two seeds. "
        "The false alarms under \"kind unseen\" and \"single seed\" are the lowest and "
        "highest over the models.",
        f"- On these days {short['interpolated']['short']} of "
        f"{short['interpolated']['planted']} `interpolated` and "
        f"{short['stale_price']['short']} of {short['stale_price']['planted']} "
        "`stale_price` faults change two rows or fewer, so there is little to find in "
        "them.",
        *_changed_steps(result["steps"]),
        "",
        "The leads file is what a user gets from the detector. Written for the copies, "
        "with every row that passes the single-file rules eligible, it has "
        f"{held['leads']:,} leads. They hold {held['held']} of the {held['faults']} "
        f"planted faults ({_percent(held['share'])}%); that many leads could hold at "
        f"most {held['most']} ({_percent(held['most_share'])}%). "
        f"{held['away_from_faults']} of the leads "
        f"({_percent(held['away_from_faults'] / max(held['leads'], 1))}%) are more than "
        f"{_REFERENCE_SLACK} rows from every planted fault and count as false alarms. "
        "Over all kinds together the detector column finds "
        f"{_percent(overall)}% of the faults and the leads file holds "
        f"{_percent(held['share'])}%. They are counted differently: the column judges "
        "each fault on its own, while the file has a fixed budget of one lead per 10,000 "
        "rows, for which the many planted faults compete.",
        "",
        "### Day check",
        "",
        "A small classifier tries to tell one day of a pair from its other days: 0.5 "
        "means it cannot, 1 that it always can. Days differ by themselves too, so each "
        "pair also has one day with its quantities and quote amounts multiplied by "
        "1,000, as a changed feed.",
        "",
        _line(["Pair", "Day", "File", "AUC", "What sets it apart"]),
        _line(["---"] * 5),
    ]
    for row in result["day_check"]:
        auc = "none" if row["auc"] is None else f"{row['auc']:.3f}"
        file = "quantities times 1,000" if row["changed"] else "as published"
        text.append(
            _line([row["pair"], row["day"], file, auc, row["top_features"] or row["why"]])
        )
    text += [
        "",
        "Derived from Binance Vision data. Binance does not endorse this work. These "
        "tables are CC BY-NC-SA 4.0.",
        "",
    ]
    return "\n".join(text)
