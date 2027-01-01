"""The benchmark: what counts as caught, the false alarms, and the table."""

import contextlib
import io
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import WINDOWS, make_day
from slow import ranks
from tickaudit import audit, benchmark, cli, daycheck, detector, faults, fetch, windows
from tickaudit.days import read_day
from tickaudit.result import RuleResult

PAIRS = ["AAAUSDT", "BBBUSDT"]
DAYS = ["2026-07-01", "2026-08-01"]
KEY = ("AAAUSDT", DAYS[0])


@pytest.fixture(scope="module", autouse=True)
def small_models():
    """Few trees, few training rows and one thread: the numbers are not the point."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(detector.PARAMS, "num_threads", 1)
        patch.setitem(daycheck.PARAMS, "num_threads", 1)
        patch.setattr(detector, "TREES", 5)
        examples = detector.examples

        def few(trades, rows, n, *more):
            return examples(trades, rows, min(n, 300), *more)

        patch.setattr(detector, "examples", few)
        yield


def _data(root, pairs=PAIRS, days=DAYS, n=4000):
    seed = 0
    for pair in pairs:
        for day in days:
            make_day(root, pair=pair, day=day, n=n, seed=seed)
            seed += 1
    return root


def _run(data, out, **how):
    how = {"pairs": PAIRS, "days": DAYS, "per_kind": 1} | how
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        result = benchmark.run(data, out, **how)
    return result, printed.getvalue()


def _spy(patch, seen, module, name):
    real = getattr(module, name)

    def recorded(*args, **how):
        given = real(*args, **how)
        seen.setdefault(name, []).append((args, how, given))
        return given

    patch.setattr(module, name, recorded)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _data(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="module")
def ran(data, tmp_path_factory, small_models):
    """One run, with what was passed on the way."""
    out = tmp_path_factory.mktemp("out")
    seen = {}
    with pytest.MonkeyPatch.context() as patch:
        _shared_settings(patch)
        for module, name in [
            (audit, "audit_folder"), (audit, "fit_days"), (audit, "learn"),
            (detector, "fit_folds"), (detector, "leads"), (detector, "raw_scores"),
            (faults, "plant"), (benchmark, "_day_check"),
            (benchmark, "_judge"),
        ]:
            _spy(patch, seen, module, name)

        learn = audit.learn  # the spy above

        def and_keep(root, audits, **how):
            # The faulted folder is gone after the run, so what it held is read now.
            seen["copy"] = {
                (a.pair, a.day): read_day(root, a.pair, a.day) for a in audits
            }
            seen["faulted_audits"] = audits
            return learn(root, audits, **how)

        patch.setattr(audit, "learn", and_keep)
        result, printed = _run(data, out)
    return {"out": out, "result": result, "printed": printed, "seen": seen}


def _loose(reference):
    """A level that one row in 100 exceeds. Days this small have no row above the real
    one, and then no false alarm would be there to count.
    """
    return np.sort(reference)[len(reference) - len(reference) // 100 - 1]


def _shared_settings(patch):
    """What the shared run changes, so that days this small show what real days show:
    a looser level, a sample that is smaller than the reference, and a leads budget
    that puts leads both on faults and off them.
    """
    patch.setattr(benchmark, "level", _loose)
    patch.setattr(benchmark, "SAMPLE", 1000)
    leads = detector.leads
    patch.setattr(detector, "leads", lambda s, e: leads(s, e, budget=4.5e-3))


def _truth(*faults_):
    return pd.DataFrame(
        faults_, columns=["pair", "day", "first_row", "last_row"]
    )


# Five faults on two pair-days: a single row, a block, one at the start of a file, one
# never near a flagged row, and one on the other day.
FIVE = _truth(
    (*KEY, 100, 100),
    (*KEY, 300, 319),
    (*KEY, 0, 0),
    (*KEY, 600, 600),
    ("AAAUSDT", DAYS[1], 100, 100),
)


def test_caught_by_hand():
    flagged = {KEY: np.array([101, 320, 1, 602, 598, 800])}
    # Row 101 is beside 100, 320 beside 319, 1 beside 0; 598 and 602 are two rows from
    # 600; the last fault's day has nothing.
    assert benchmark.caught(FIVE, flagged).tolist() == [True, True, True, False, False]
    assert benchmark.caught(FIVE, flagged, slack=0).tolist() == [False] * 5
    assert benchmark.caught(FIVE, flagged, slack=2).tolist() == [
        True, True, True, True, False
    ]
    flagged = {KEY: [99, 299], ("AAAUSDT", DAYS[1]): [100]}
    assert benchmark.caught(FIVE, flagged).tolist() == [True, True, False, False, True]
    assert benchmark.caught(FIVE, {KEY: [305]}).tolist() == [
        False, True, False, False, False
    ]


def test_false_alarms_by_hand():
    other = ("AAAUSDT", DAYS[1])
    # Zones of 8 rows: 92-108, 292-327, 0-8, 592-608 on the first day, 92-108 on the
    # second: 17 + 36 + 9 + 17 + 17 = 96 rows of 2,000.
    flagged = {KEY: [91, 92, 108, 109, 327, 328, 8, 9], other: [100, 500]}
    n_rows = {KEY: 1000, other: 1000}
    # Outside the zones: 91, 109, 328, 9 and 500.
    assert benchmark.false_alarms(FIVE, flagged, n_rows) == pytest.approx(
        1e4 * 5 / 1904
    )
    assert benchmark.false_alarms(FIVE.iloc[:0], flagged, n_rows) == 1e4 * 10 / 2000
    # With no slack 92, 108, 327, 8 and 9 are outside the faults too.
    assert benchmark.false_alarms(FIVE, flagged, n_rows, slack=0) == pytest.approx(
        1e4 * 9 / (2000 - 24)
    )


def test_level_is_exceeded_by_at_most_one_in_ten_thousand():
    scores = np.random.default_rng(0).permutation(20_000).astype(float)
    assert benchmark.level(scores) == 19_997  # floor(2.0) = 2 rows above
    assert (scores > benchmark.level(scores)).sum() == 2
    assert benchmark.level(scores[scores < 19_999]) == 19_997  # floor(1.9999) = 1
    assert benchmark.level(np.arange(9999.0)) == 9998  # none above
    tied = np.concatenate([np.zeros(19_990), np.ones(10)])
    assert benchmark.level(tied) == 1  # ten tie at the top, so none is above
    with pytest.raises(ValueError):
        benchmark.level(np.empty(0))


def test_judge_is_strictly_above_the_level_of_the_reference():
    needed = np.arange(0, 40_000, 2)  # 20,000 rows that have a score
    scores = np.zeros(len(needed))
    reference = needed[:10_000]  # one row may be above
    scores[:3] = 5.0, 3.0, 2.0  # rows 0, 2, 4: the level is 3
    at = np.searchsorted(needed, [30_000, 32_000, 34_002])
    scores[at] = 3.0, 3.5, 100.0
    truth = _truth(
        (*KEY, 30_000, 30_000), (*KEY, 32_001, 32_001), (*KEY, 34_000, 34_001)
    )
    hit, above = benchmark._judge(scores, needed, reference, truth)
    assert hit.tolist() == [False, True, True]  # equal is not above; beside counts
    assert above == 1


def test_rows_to_score_by_hand():
    clean = np.ones(200, bool)
    clean[[5, 100]] = False
    truth = _truth((*KEY, 100, 101), (*KEY, 199, 199))
    needed, reference = benchmark._rows(truth, clean)
    untouched = set(range(200)) - set(range(92, 110)) - set(range(191, 200)) - {5}
    assert set(reference) == untouched
    # Rule-failing row 100 is planted, so it is scored; row 98 is near but not beside.
    assert set(needed) == untouched | {99, 100, 101, 102, 198, 199}


def test_sample_is_fixed_and_never_larger_than_asked(monkeypatch):
    monkeypatch.setattr(benchmark, "SAMPLE", 50)
    reference = np.arange(0, 400, 2)
    first = benchmark._sample(reference, np.random.default_rng(3))
    assert len(first) == 50 and len(set(first)) == 50 and set(first) <= set(reference)
    assert first.max() > 200  # from all over the day, not its first rows
    assert np.array_equal(first, benchmark._sample(reference, np.random.default_rng(3)))
    assert np.array_equal(first, np.sort(first))
    small = np.arange(10)
    assert np.array_equal(benchmark._sample(small, np.random.default_rng(3)), small)


def test_wilson_by_hand():
    assert benchmark.wilson(0, 10) == pytest.approx((0, 0.27753), abs=1e-5)
    assert benchmark.wilson(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert benchmark.wilson(180, 180) == pytest.approx((0.97911, 1), abs=1e-5)


def test_only_failed_rules_catch_and_cut_spans_raise():
    def result(rule, status, first, last):
        spans = pd.DataFrame({"first_row": [first], "last_row": [last], "detail": [""]})
        return RuleResult(rule, status, spans, "")

    def day(*results):
        found = audit.DayAudit(*KEY, 100, list(results), None)
        found.spans = {r.rule: 1 for r in results}
        return found

    some = day(
        result("positive", "fail", 3, 4), result("silence", "listed", 10, 20),
        result("agg_ids", "fail", 50, 50),
    )
    assert benchmark._rule_rows([some], benchmark.SINGLE)[KEY].tolist() == [3, 4]
    assert benchmark._rule_rows([some], benchmark.CROSS)[KEY].tolist() == [50]
    some.spans["positive"] = audit.MAX_SPANS + 1
    with pytest.raises(ValueError, match="positive"):
        benchmark._rule_rows([some], benchmark.SINGLE)


def _methods():
    """Every name under which `_table` looks for hits."""
    return [
        "rules_single", "rules_cross", "detector",
        *(f"seed{i}" for i in windows.SEEDS), "two_seeds", *benchmark.refit_sets(),
        "robust_z", "isolation_forest",
    ]


def test_the_table_takes_each_kind_from_its_own_refit():
    names = list(faults.KINDS)
    truth = pd.DataFrame(
        {
            "kind": np.repeat(names, 2),
            "pair": ["AAAUSDT", "BBBUSDT"] * len(names),
        }
    )
    sets = benchmark.refit_sets()
    assert len(sets) == 11 and frozenset() not in sets
    hits = {m: np.zeros(len(truth), bool) for m in _methods()}
    # Each refit catches only the first fault of the kinds it was made for, and every
    # other refit's faults are left alone.
    for removed in sets:
        for i, name in enumerate(truth["kind"]):
            if faults.KINDS[name].reproduced_by == removed and i % 2 == 0:
                hits[removed][i] = True
    hits["two_seeds"] = np.ones(len(truth), bool)
    hits["rules_single"] = truth["kind"].to_numpy() == "quote_wrong"
    hits["detector"] = truth["pair"].to_numpy() == "BBBUSDT"
    hits["seed0"] = truth["kind"].to_numpy() == "replay"
    kinds, by_pair = benchmark._table(truth, hits)
    for name, row in kinds.items():
        cells = row["columns"]
        reused = not faults.KINDS[name].reproduced_by
        assert row["unseen_reuses_full_model"] == reused
        assert cells["detector_unseen"]["caught"] == (2 if reused else 1), name
        assert cells["detector_unseen"]["planted"] == 2
        assert cells["detector"]["rate"] == 0.5
        assert cells["rules_and_detector"]["caught"] == (2 if name == "quote_wrong" else 1)
        assert by_pair["AAAUSDT"][name]["detector"]["caught"] == 0
        assert by_pair["BBBUSDT"][name]["detector"]["rate"] == 1
        assert by_pair["BBBUSDT"][name]["detector"]["planted"] == 1
        assert row["lowest_single_seed"] == 0
        assert row["highest_single_seed"] == (1 if name == "replay" else 0)


def test_unseen_removes_the_pairs(ran):
    fits = [how for _, how, _ in ran["seen"]["fit_folds"]]
    full, refits = fits[0], fits[1:]
    assert "allowed" not in full and "seeds" not in full  # five seeds, every edit
    assert all(list(how["seeds"]) == [0, 1] for how in refits)
    wanted = {
        windows.EDITS - kind.reproduced_by
        for kind in faults.KINDS.values()
        if kind.reproduced_by
    }
    assert len(refits) == len(wanted) and {how["allowed"] for how in refits} == wanted
    for name, kind in faults.KINDS.items():
        row = ran["result"]["kinds"][name]
        assert row["unseen_reuses_full_model"] == (not kind.reproduced_by)
        assert row["removed_edits"] == sorted(map(list, kind.reproduced_by))
    text = (ran["out"] / "benchmark.md").read_text(encoding="utf-8")
    marked = [x for x in text.splitlines() if x.startswith("|") and "†" in x]
    assert len(marked) == 3


def test_same_path_as_audit(ran, data):
    seen = ran["seen"]
    audited = [args[0] for args, _, _ in seen["audit_folder"]]
    faulted = seen["plant"][0][0][1]
    assert audited == [data, faulted]
    assert len(seen["fit_days"]) == 1 and len(seen["learn"]) == 1
    fitted = seen["fit_days"][0][2]
    args, how, (leads, _) = seen["learn"][0]
    assert args[0] == faulted and how["fitted"] is fitted
    assert how["eligible"] is fitted.clean
    assert len(seen["leads"]) == len(PAIRS) * len(DAYS)
    assert ran["result"]["leads_file"]["leads"] == len(leads)
    # One pass of features for each pair-day's table, and one for its leads.
    assert len(seen["raw_scores"]) == 2 * len(PAIRS) * len(DAYS)


def test_every_scored_column_recounted(ran, data, tmp_path, monkeypatch):
    """From a second planting of the same seed: the models the run fitted, one at a
    time and ranked by plain Python, forests fitted again, and `robust_z`.
    """
    truth = faults.plant(data, tmp_path / "copy", PAIRS, DAYS, per_kind=1, seed=0)
    fitted = ran["seen"]["fit_days"][0][2]
    (_, _, full), *refits = ran["seen"]["fit_folds"]
    refits = {windows.EDITS - how["allowed"]: models for _, how, models in refits}
    clean = fitted.clean
    rows, references = {}, {}
    for key, mask in clean.items():
        mine = truth[(truth["pair"] == key[0]) & (truth["day"] == key[1])]
        rows[key], references[key] = benchmark._rows(mine, mask)
    monkeypatch.setattr(benchmark, "SAMPLE", 1000)
    rng = np.random.default_rng(0)
    samples = {
        (d.pair, d.day): benchmark._sample(references[d.pair, d.day], rng)
        for d in fitted.days
    }

    def ranked(scorers, among=references):
        """`scorers` holds, by held-out day, functions of the features."""
        out = {}
        for day in fitted.days:
            key = day.pair, day.day
            step = detector.price_step(full[day.day][0].steps, day)
            out[key] = ranks(day, step, scorers[day.day], rows[key], among[key])
        return out

    def scored(models, among=references):
        predict = {
            held: [model.booster.predict for model in fold]
            for held, fold in models.items()
        }
        return ranked(predict, among)

    def pick(models, some):
        return {held: fold[some] for held, fold in models.items()}

    again = [detector.fit_forests(fitted.days, [seed], clean) for seed in range(5)]
    forests = {
        held: [detector.forest_scorer(one[held][0]) for one in again] for held in DAYS
    }
    scores = {
        "detector": scored(full),
        "two": scored(pick(full, slice(0, 2)), samples),
        **{f"seed{i}": scored(pick(full, slice(i, i + 1))) for i in range(5)},
        **{removed: scored(models, samples) for removed, models in refits.items()},
        "forest": ranked(forests),
        "z": {(d.pair, d.day): detector.robust_z(d) for d in fitted.days},
    }
    hits, alarms, pair_alarms = {}, {}, {}
    for name, of in scores.items():
        among = samples if name == "two" or name in refits else references
        flagged, above, n = {}, {}, {}
        for key, reference in among.items():
            line = _loose(of[key][reference])
            flagged[key] = rows[key][of[key][rows[key]] > line]
            over = int((of[key][reference] > line).sum())
            above[key[0]] = above.get(key[0], 0) + over
            n[key[0]] = n.get(key[0], 0) + len(reference)
        hits[name] = benchmark.caught(truth, flagged)
        alarms[name] = 1e4 * sum(above.values()) / sum(n.values())
        for pair in PAIRS:
            pair_alarms.setdefault(pair, {})[name] = 1e4 * above[pair] / n[pair]
    single = benchmark.caught(
        truth, {key: np.flatnonzero(~mask) for key, mask in clean.items()}
    )

    result = ran["result"]
    assert result["reference_rows"] == sum(map(len, references.values()))
    assert result["sample_rows"] == 1000 * len(references)
    by_pair = result["false_alarms_by_pair_per_10000"]
    assert sorted(by_pair) == PAIRS
    for said, recounted in [
        (result["false_alarms_per_10000"], alarms),
        *((by_pair[pair], pair_alarms[pair]) for pair in PAIRS),
    ]:
        assert set(said) == set(result["false_alarms_per_10000"])
        assert said["detector"] == recounted["detector"] > 0
        assert said["detector_two_seeds"] == recounted["two"]
        assert said["robust_z"] == recounted["z"]
        assert said["isolation_forest"] == recounted["forest"]
        assert said["rules_single"] == said["rules_cross"] == 0
        assert said["rules_and_detector"] == said["detector"]
        for name, models in [("detector_unseen", list(refits)),
                             ("single_seed", [f"seed{i}" for i in range(5)])]:
            among = [recounted[model] for model in models]
            assert said[name] == [min(among), max(among)]
    for name, kind in result["kinds"].items():
        at = truth["kind"] == name
        removed = faults.KINDS[name].reproduced_by
        cells = {column: cell["caught"] for column, cell in kind["columns"].items()}
        assert cells["detector"] == hits["detector"][at].sum(), name
        assert cells["detector_two_seeds"] == hits["two"][at].sum(), name
        assert cells["detector_unseen"] == hits[removed or "two"][at].sum(), name
        assert cells["robust_z"] == hits["z"][at].sum(), name
        assert cells["isolation_forest"] == hits["forest"][at].sum(), name
        union = (hits["detector"] | single)[at].sum()
        assert cells["rules_and_detector"] == union, name
        seeds = [hits[f"seed{i}"][at].mean() for i in range(5)]
        assert kind["lowest_single_seed"] == min(seeds), name
        assert kind["highest_single_seed"] == max(seeds), name


def test_rules_catch_on_the_copy_and_alarm_on_the_original(ran):
    result = ran["result"]
    wrong = result["kinds"]["quote_wrong"]["columns"]
    assert wrong["rules_single"]["caught"] == len(PAIRS) * len(DAYS)
    assert result["kinds"]["deleted"]["columns"]["rules_cross"]["rate"] == 1
    alarms = result["false_alarms_per_10000"]
    assert alarms["rules_single"] == 0 and alarms["rules_cross"] == 0
    total = alarms["rules_single"] + alarms["detector"]
    assert alarms["rules_and_detector"] == total


def test_leads_line_by_hand():
    n_rows = {KEY: 1000, ("AAAUSDT", DAYS[1]): 1000}
    # Five leads on the first day, which has four faults; none on the second.
    # Row 101 holds the fault at 100. Rows 8 and 602 hold none, yet are within eight
    # rows of one. Rows 330 and 500 are further than that from every fault.
    leads = pd.DataFrame(
        {"pair": KEY[0], "day": KEY[1], "row": [101, 330, 8, 500, 602]}
    )
    assert benchmark._leads_line(FIVE, leads, n_rows) == {
        "leads": 5, "away_from_faults": 2, "faults": 5, "held": 1, "share": 0.2,
        "most": 4, "most_share": 0.8,
    }


def test_leads_line(ran, data, tmp_path):
    (_, _, (leads, _)), = ran["seen"]["learn"]
    truth = faults.plant(data, tmp_path / "copy", PAIRS, DAYS, per_kind=1, seed=0)
    held, away = set(), 0
    for row in leads.itertuples():
        mine = truth[(truth["pair"] == row.pair) & (truth["day"] == row.day)]
        near = 0
        for fault in mine.itertuples():
            if fault.first_row - 1 <= row.row <= fault.last_row + 1:
                held.add(fault.fault_id)
            near += fault.first_row - 8 <= row.row <= fault.last_row + 8
        away += not near
    line = ran["result"]["leads_file"]
    per_day = leads.groupby(["pair", "day"]).size()
    assert line["leads"] == len(leads)
    assert line["held"] == len(held) and line["away_from_faults"] == away
    assert line["faults"] == 18 * len(PAIRS) * len(DAYS)
    assert line["most"] == sum(min(n, 18) for n in per_day)
    assert line["share"] == line["held"] / line["faults"]
    assert line["most_share"] == line["most"] / line["faults"]
    # Leads on faults and off them, and three figures that cannot pass for each other.
    assert 0 < line["held"] < line["most"] and 0 < away < len(leads)
    assert len({line["held"], line["most"], away, line["faults"]}) == 4
    detected = ran["result"]["kinds"].values()
    assert line["held"] != sum(k["columns"]["detector"]["caught"] for k in detected)


def test_every_rate_has_its_false_alarm(ran):
    result = ran["result"]
    alarms = result["false_alarms_per_10000"]
    columns = set(result["kinds"]["replay"]["columns"])
    assert columns | {"single_seed"} == set(alarms)
    assert all(value is not None for value in alarms.values())
    for name in ("detector_unseen", "single_seed"):
        low, high = alarms[name]
        assert 0 <= low <= high
    text = (ran["out"] / "benchmark.md").read_text()
    table = [line for line in text.splitlines() if line.startswith("|")]
    header = next(line for line in table if line.startswith("| Fault "))
    row = next(line for line in table if line.startswith("| False alarms "))
    cells = [cell.strip() for cell in row.split("|")[1:-1]]
    assert len(cells) == len(header.split("|")) - 2
    assert all(cells[2:]), cells


def test_columns_in_order_and_kinds_in_words(ran):
    text = (ran["out"] / "benchmark.md").read_text()
    header = next(x for x in text.splitlines() if x.startswith("| Fault "))
    assert [cell.strip() for cell in header.split("|")[1:-1]] == [
        "Fault", "Planted", "Single-file rules", "Detector", "Detector, two seeds",
        "Detector, kind unseen", "Lowest to highest single seed",
        "Single-file rules plus detector", "Robust z-score", "Isolation forest",
        "Cross-file rules",
    ]
    assert list(benchmark.WORDS) == list(faults.KINDS)
    for name, words in benchmark.WORDS.items():
        assert f"| {words} (`{name}`) | {len(PAIRS) * len(DAYS)} |" in text


def test_each_interval_is_of_its_own_cell(ran):
    result = ran["result"]
    for kinds in [
        {name: kind["columns"] for name, kind in result["kinds"].items()},
        *result["by_pair"].values(),
    ]:
        for cells in kinds.values():
            for cell in cells.values():
                said = benchmark.wilson(cell["caught"], cell["planted"])
                assert cell["interval"] == list(said)


def test_a_day_without_a_score_says_why(ran):
    result = dict(ran["result"])
    row = dict(result["day_check"][0], auc=None, top_features="", why="too few minutes")
    result["day_check"] = [row]
    assert "| none | too few minutes |" in benchmark._markdown(result)


@pytest.mark.parametrize("column", ["below the file", "above the file"])
def test_the_column_and_the_leads_file_are_both_stated(ran, column):
    result = json.loads(json.dumps(ran["result"]))
    cells = [kind["columns"]["detector"] for kind in result["kinds"].values()]
    for cell in cells:
        cell["caught"] = 0 if column == "below the file" else cell["planted"]
    # One kind far larger than the rest: the share is of all faults together, not the
    # mean of the kinds' rates.
    cells[0]["planted"], cells[0]["caught"] = 66, 33
    found, planted = (sum(c[k] for c in cells) for k in ("caught", "planted"))
    share = f"{100 * found / planted:.0f}"
    held = f"{100 * result['leads_file']['share']:.0f}"
    assert share == ("25" if column == "below the file" else "75")
    assert (int(share) < int(held)) == (column == "below the file")
    text = benchmark._markdown(result)
    assert (
        f"Over all kinds together the detector column finds {share}% of the faults and "
        f"the leads file holds {held}%." in text
    )
    assert "higher than the share" not in text


def test_a_changed_step_is_named(ran):
    said = "may be too low"
    assert said not in benchmark._markdown(ran["result"])
    result = dict(ran["result"])
    steps = [dict(step) for step in result["steps"]]
    steps[1]["quantity_step"] = 1000
    steps[2]["price_step"] = None
    result["steps"] = steps
    text = benchmark._markdown(result)
    assert said in text and "an ordinary file with one such block would not" in text
    assert "One rule checks that prices and quantities sit on a fixed step" in text
    assert "the single-file columns of the `foreign_rows` row may be too low" in text
    assert "grid" not in text
    assert "AAAUSDT 2026-08-01: quantity step 0.001, in the copy 0.00001" in text
    assert "BBBUSDT 2026-07-01: price step 0.01, in the copy unknown" in text
    assert "AAAUSDT 2026-07-01:" not in text and "BBBUSDT 2026-08-01:" not in text


def test_two_seeds_and_refits_share_one_sample_of_the_untouched_rows(ran):
    calls = ran["seen"]["_judge"]
    per_day = 1 + len(windows.SEEDS) + 1 + 11 + 2
    assert len(calls) == per_day * len(PAIRS) * len(DAYS)
    for at in range(0, len(calls), per_day):
        references = [args[2] for args, _, _ in calls[at : at + per_day]]
        full, sample = references[0], references[6]
        assert len(sample) == 1000 < len(full) and set(sample) <= set(full)
        for reference in [*references[1:6], *references[-2:]]:
            assert np.array_equal(reference, full)
        for reference in references[6:-2]:
            assert np.array_equal(reference, sample)


class _Enough(Exception):
    pass


def test_the_seed_places_the_faults_and_picks_the_changed_day(data, tmp_path, monkeypatch):
    seen = {}
    _spy(monkeypatch, seen, faults, "plant")
    _spy(monkeypatch, seen, benchmark, "_day_check")

    def enough(days):
        raise _Enough

    monkeypatch.setattr(audit, "fit_days", enough)
    with pytest.raises(_Enough):
        _run(data, tmp_path / "out", seed=1)
    (_, _, planted), = seen["plant"]
    one, none = (
        faults.plant(data, tmp_path / f"seed{seed}", PAIRS, DAYS, per_kind=1, seed=seed)
        for seed in (1, 0)
    )
    assert planted.equals(one) and not planted.equals(none)
    (_, _, table), = seen["_day_check"]
    assert [r["day"] for r in table if r["changed"]] == [DAYS[1]] * len(PAIRS)


def test_a_day_is_read_at_its_pairs_step_too(data, monkeypatch):
    day = read_day(data, *KEY)
    steps = []

    def recorded(day, step, scorers, rows):
        steps.append(step)
        raise _Enough

    class Fake:
        steps = {KEY[0]: 10**8}  # a hundred times the day's own

        class booster:
            predict = None

    monkeypatch.setattr(detector, "raw_scores", recorded)
    fitted = audit.Fitted([day], {KEY: np.ones(len(day.trades), bool)}, {KEY[1]: [Fake()]})
    truth = _truth((*KEY, 100, 100))
    forests = {KEY[1]: []}
    with pytest.raises(_Enough):
        benchmark._score_day(day, truth, fitted, {}, forests, np.random.default_rng(0))
    assert steps == [10**8]


def test_the_five_seeds_are_named_once():
    assert list(windows.SEEDS) == [0, 1, 2, 3, 4]
    assert detector.fit_folds.__defaults__[0] is windows.SEEDS
    assert not hasattr(benchmark, "SEEDS") and not hasattr(benchmark, "methods")


a_folder = pytest.mark.skipif(WINDOWS, reason="Windows cannot replace a link to a folder")


@pytest.mark.parametrize("target", ["a file", pytest.param("a folder", marks=a_folder)])
def test_a_link_under_a_result_name_is_replaced(tmp_path, target):
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    if target == "a file":
        elsewhere.write_text("kept")
    else:
        elsewhere.mkdir()
    for name in benchmark.FILES:
        (out / name).symlink_to(elsewhere)
    benchmark._write(out, {name: f"new {name}" for name in benchmark.FILES})
    for name in benchmark.FILES:
        assert not (out / name).is_symlink() and (out / name).read_text() == f"new {name}"
    assert elsewhere.read_text() == "kept" if target == "a file" else not any(
        elsewhere.iterdir()
    )
    assert sorted(p.name for p in out.iterdir()) == sorted(benchmark.FILES)


@pytest.mark.parametrize("fails", ["writing", "replacing"])
def test_a_failed_write_leaves_the_old_pair_or_none(tmp_path, monkeypatch, fails):
    for name in benchmark.FILES:
        (tmp_path / name).write_text("old")
    calls = []

    def second_time_full(real):
        def call(*args, **how):
            calls.append(1)
            if len(calls) == 2:
                raise OSError(28, "No space left on device")
            return real(*args, **how)

        return call

    if fails == "writing":
        monkeypatch.setattr(benchmark, "open", second_time_full(open), raising=False)
    else:
        monkeypatch.setattr(benchmark.os, "replace", second_time_full(benchmark.os.replace))
    with pytest.raises(OSError):
        benchmark._write(tmp_path, {name: "new" for name in benchmark.FILES})
    left = {p.name: p.read_text() for p in tmp_path.iterdir()}
    assert left == ({name: "old" for name in benchmark.FILES} if fails == "writing" else {})


def test_a_failed_planting_names_no_folder_to_empty(tmp_path):
    data = _data(tmp_path / "data", days=DAYS[:1])
    for seed, pair in enumerate(PAIRS):
        make_day(data, pair=pair, day=DAYS[1], n=500, seed=seed)
    with pytest.raises(ValueError, match="too short") as said:
        _run(data, tmp_path / "out")
    assert "empt" not in str(said.value) and "faulted-" not in str(said.value)


def test_the_printed_cells_are_those_of_the_json(ran):
    text = (ran["out"] / "benchmark.md").read_text(encoding="utf-8")
    rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in text.splitlines() if line.startswith("|")
    ]
    columns = dict(zip(rows[0], zip(*rows[2:21])))  # eighteen kinds and false alarms
    headings = {
        "rules_single": "Single-file rules", "detector": "Detector",
        "detector_two_seeds": "Detector, two seeds",
        "detector_unseen": "Detector, kind unseen",
        "rules_and_detector": "Single-file rules plus detector",
        "robust_z": "Robust z-score", "isolation_forest": "Isolation forest",
        "rules_cross": "Cross-file rules",
    }
    result = ran["result"]
    for column, heading in headings.items():
        for kind, printed in zip(result["kinds"].values(), columns[heading]):
            cell = kind["columns"][column]
            low, high = cell["interval"]
            said = f"{100 * cell['rate']:.0f} ({100 * low:.0f}-{100 * high:.0f})"
            assert printed.removesuffix(" †") == said, (column, kind["words"])
        alarms = result["false_alarms_per_10000"][column]
        if isinstance(alarms, list):
            assert columns[heading][-1] == f"{alarms[0]:.2f} to {alarms[1]:.2f}"
        else:
            assert columns[heading][-1] == f"{alarms:.2f}"
    spread = columns["Lowest to highest single seed"]
    for kind, printed in zip(result["kinds"].values(), spread):
        low, high = kind["lowest_single_seed"], kind["highest_single_seed"]
        assert printed == f"{100 * low:.0f} to {100 * high:.0f}"
    low, high = result["false_alarms_per_10000"]["single_seed"]
    assert spread[-1] == f"{low:.2f} to {high:.2f}"


def test_steps_are_the_originals_and_the_copys(capsys):
    cents = pd.DataFrame({"price": np.arange(1, 2001) * 10**6, "qty": [10**5] * 2000})
    finer = cents.assign(price=cents["price"] + 10**5, qty=10**4)
    (step,) = benchmark._steps({KEY: cents}, {KEY: finer})
    assert step["original_price_step"] == 10**6 and step["price_step"] == 10**5
    assert step["original_quantity_step"] == 10**5 and step["quantity_step"] == 10**4
    assert "price step 0.001 (original 0.01)" in capsys.readouterr().out


def test_each_forest_draws_its_rows_by_its_own_seed(data, monkeypatch):
    days = [read_day(data, "AAAUSDT", day) for day in DAYS]
    clean = {(d.pair, d.day): np.ones(len(d.trades), bool) for d in days}
    draw, drawn = detector._draw, []

    def recorded(rows, n, rng):
        drawn.append(draw(rows, n, rng))
        return drawn[-1]

    monkeypatch.setattr(detector, "_draw", recorded)
    detector.fit_forests(days, [0, 1], clean, max_rows=100)
    assert len(drawn) == 4  # two held-out days, two seeds
    for seed, rows in zip([0, 1, 0, 1], drawn):
        sound = np.arange(len(days[0].trades))
        assert np.array_equal(rows, draw(sound, 100, np.random.default_rng(seed)))


def test_what_is_said_under_the_table(ran):
    text = (ran["out"] / "benchmark.md").read_text()
    short = ran["result"]["short_blocks"]
    said = (
        f"{short['interpolated']['short']} of {short['interpolated']['planted']} "
        f"`interpolated` and {short['stale_price']['short']} of "
        f"{short['stale_price']['planted']} `stale_price` faults change two rows or "
        "fewer"
    )
    assert said in text
    assert "one in 10,000" in text and "not for unknown errors in other files" in text
    assert "two rows with the same score" in text
    held = ran["result"]["leads_file"]
    assert f"hold {held['held']} of the {held['faults']} planted faults" in text
    assert f"at most {held['most']} (" in text
    away = held["away_from_faults"]
    share = f"{100 * away / held['leads']:.0f}"
    assert (
        f"{away} of the leads ({share}%) are more than 8 rows from every planted fault"
        in text
    )
    assert "with 2 seeds; \"two seeds\"" in text
    assert "at most 1,000 untouched rows per pair and day" in text
    for said in (
        "What it picks out is a lead: a row to check, not a proven error",
        "how unusual a price change is for the day",
        "a standard method for finding outliers",
        "simple methods put there for comparison",
        "The rules are exact checks, for example that trade ids rise by one",
        "Single-file rules need only the trades file",
        "aggregated trades and candles",
        "planted in the trades file only",
        "bought data often comes without them",
        "Where many rows share a score, fewer than one in 10,000 lie above the level",
        "averages the scores of its 5 training seeds",
        "\"Lowest to highest single seed\"",
        "so the detector's rate can lie outside that range",
        "can come out higher than the full detector",
        "faults change two rows or fewer, so there is little to find in them",
        "count as false alarms",
        "a fixed budget of one lead per 10,000 rows",
        "as if the faults were independent",
        "Binance does not endorse this work",
        "names every trade of a minute whose candle does not fit",
        "tells which minute is wrong, not which trade",
    ):
        assert said in text, said
    for sentence in text.replace("not a proven error", "").split(". "):
        assert not ("lead" in sentence.lower().split() and "error" in sentence.lower())


def test_short_blocks_are_counted_from_the_rows(data, tmp_path):
    original = read_day(data, *KEY).trades
    copy = original.copy()
    copy.loc[100:119, "price"] += 1  # twenty rows changed
    copy.loc[[300, 319], "price"] += 1  # two, far apart
    truth = pd.DataFrame(
        {
            "kind": ["stale_price", "stale_price", "interpolated"],
            "pair": KEY[0], "day": KEY[1],
            "first_row": [99, 299, 299], "last_row": [118, 318, 318],
        }
    )
    # One row gone before them all: rows are matched by trade id, not by position.
    copy = copy.drop(index=10).reset_index(drop=True)
    found = benchmark._short_blocks(truth, {KEY: copy}, {KEY: original})
    assert found == {
        "interpolated": {"short": 1, "planted": 1},
        "stale_price": {"short": 1, "planted": 2},
    }


def test_day_table(ran, data):
    (days, _), _, _ = ran["seen"]["_day_check"][0]
    for day in days:  # the files without faults
        assert day.trades.equals(read_day(data, day.pair, day.day).trades)
    table = ran["result"]["day_check"]
    clean = [(r["pair"], r["day"]) for r in table if not r["changed"]]
    assert clean == [(pair, day) for pair in PAIRS for day in DAYS]
    changed = [(r["pair"], r["day"]) for r in table if r["changed"]]
    assert changed == [(pair, DAYS[0]) for pair in PAIRS]  # position 0 % 2
    text = (ran["out"] / "benchmark.md").read_text()
    assert f"| AAAUSDT | {DAYS[0]} | quantities times 1,000 |" in text
    assert f"| AAAUSDT | {DAYS[0]} | as published |" in text


def test_the_changed_day_goes_by_the_seed(data):
    days = [read_day(data, pair, day) for pair in PAIRS for day in DAYS]
    before = [day.trades["qty"].sum() for day in days]
    given = []

    def scores(some):
        given.append([day.trades[["qty", "quote"]].sum().tolist() for day in some])
        rows = [(d.pair, d.day, np.nan, "") for d in some]
        out = pd.DataFrame(rows, columns=["pair", "day", "auc", "top_features"])
        out.attrs["why"] = {(d.pair, d.day): "none" for d in some}
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(daycheck, "day_scores", scores)
        table = benchmark._day_check(days, seed=1)
    assert [(r["pair"], r["day"]) for r in table if r["changed"]] == [
        (pair, DAYS[1]) for pair in PAIRS
    ]
    assert [r["auc"] for r in table] == [None] * 6
    plain, changed = given
    for day, was, now in zip(days, plain, changed):
        factor = 1000 if day.day == DAYS[1] else 1
        assert now == [was[0] * factor, was[1] * factor]
    assert [day.trades["qty"].sum() for day in days] == before  # not changed in place


def test_json_holds_no_path_and_the_steps(ran, data):
    text = (ran["out"] / "benchmark.json").read_text()
    for path in (data, ran["out"]):
        assert str(path) not in text and path.name not in text
    assert "faulted-" not in text
    told = json.loads(text)
    assert told == ran["result"]
    assert set(told["versions"]) == {
        "python", "numpy", "pandas", "scikit-learn", "lightgbm"
    }
    assert [(s["pair"], s["day"]) for s in told["steps"]] == [
        (pair, day) for pair in PAIRS for day in DAYS
    ]
    for step in told["steps"]:
        assert step["price_step"] == step["original_price_step"] == 1_000_000
        assert step["quantity_step"] == step["original_quantity_step"] == 100_000
    assert set(told["by_pair"]) == set(PAIRS)
    assert told["seed"] == 0 and told["pairs"] == PAIRS and told["days"] == DAYS
    assert told["faults_per_kind_and_pair_day"] == 1


def test_a_line_for_every_stage(ran):
    printed = ran["printed"]
    for stage in (
        "Auditing the untouched days", "Day check", "Planting", "Auditing the copy",
        "price step 0.01 (original 0.01)", "Fitting the detector",
        "Refit 11 of 11", "Fitting the isolation forests",
        "Scoring AAAUSDT 2026-07-01", "The leads file",
    ):
        assert stage in printed, stage


def test_nothing_but_the_table_is_left(ran):
    assert sorted(p.name for p in ran["out"].iterdir()) == [
        "benchmark.json", "benchmark.md"
    ]


def test_same_seed_same_table(ran, data, tmp_path, monkeypatch):
    _shared_settings(monkeypatch)
    (tmp_path / "again").mkdir()
    (tmp_path / "kept").write_text("kept")
    (tmp_path / "again" / "benchmark.json").symlink_to(tmp_path / "kept")
    _run(data, tmp_path / "again")
    assert (tmp_path / "kept").read_text() == "kept"
    for name in benchmark.FILES:
        assert (tmp_path / "again" / name).read_bytes() == (ran["out"] / name).read_bytes()


def test_rule_alarms_are_those_of_the_files_without_faults(data, tmp_path):
    copy = tmp_path / "data"
    shutil.copytree(data, copy)
    path = copy / f"spot/daily/trades/AAAUSDT/AAAUSDT-trades-{DAYS[0]}.csv"
    lines = path.read_text().splitlines()
    fields = lines[7].split(",")
    fields[3] = "1.00000000"  # a wrong quote amount
    lines[7] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    result, _ = _run(copy, tmp_path / "out")
    alarms = result["false_alarms_per_10000"]
    assert alarms["rules_single"] == 1e4 * 1 / 16_000
    # The candle of that row's minute no longer adds up, so its whole minute is flagged.
    minute = read_day(copy, *KEY).trades["us"] // 60_000_000
    flagged = int((minute == minute[7]).sum())
    assert flagged > 1 and alarms["rules_cross"] == 1e4 * flagged / 16_000
    by_pair = result["false_alarms_by_pair_per_10000"]
    assert by_pair["AAAUSDT"]["rules_single"] == 1e4 * 1 / 8_000
    assert by_pair["AAAUSDT"]["rules_cross"] == 1e4 * flagged / 8_000
    assert by_pair["BBBUSDT"]["rules_single"] == by_pair["BBBUSDT"]["rules_cross"] == 0
    total = alarms["rules_single"] + alarms["detector"]
    assert alarms["rules_and_detector"] == total


@pytest.mark.parametrize("stop", [ValueError("broke"), KeyboardInterrupt()])
def test_the_faulted_folder_is_removed(data, tmp_path, monkeypatch, stop):
    out = tmp_path / "out"
    held = []

    def broken(days):
        held.extend(out.glob("faulted-*/truth.csv"))
        raise stop

    monkeypatch.setattr(audit, "fit_days", broken)
    with pytest.raises(type(stop)):
        _run(data, out)
    assert held and list(out.iterdir()) == []


def test_an_unreadable_day_stops_the_run(data, tmp_path):
    copy = tmp_path / "data"
    shutil.copytree(data, copy)
    (copy / f"spot/daily/trades/AAAUSDT/AAAUSDT-trades-{DAYS[0]}.csv").write_text("")
    with pytest.raises(ValueError, match="AAAUSDT 2026-07-01.*empty"):
        _run(copy, tmp_path / "out")


def test_absent_names_every_missing_file(tmp_path):
    _data(tmp_path, pairs=PAIRS[:1], days=DAYS[:1], n=100)
    (tmp_path / f"spot/daily/klines/AAAUSDT/1m/AAAUSDT-1m-{DAYS[0]}.csv").unlink()
    assert benchmark.absent(tmp_path, PAIRS[:1], DAYS) == [
        f"spot/daily/klines/AAAUSDT/1m/AAAUSDT-1m-{DAYS[0]}.zip",
        f"spot/daily/trades/AAAUSDT/AAAUSDT-trades-{DAYS[1]}.zip",
        f"spot/daily/aggTrades/AAAUSDT/AAAUSDT-aggTrades-{DAYS[1]}.zip",
        f"spot/daily/klines/AAAUSDT/1m/AAAUSDT-1m-{DAYS[1]}.zip",
    ]
    with pytest.raises(ValueError, match="not there"):
        _run(tmp_path, tmp_path / "out", pairs=PAIRS[:1])


def test_defaults_are_the_benchmark():
    pairs, days = benchmark.run.__defaults__[1:3]
    assert benchmark.run.__defaults__[0] == 0 and benchmark.run.__defaults__[3] == 10
    assert pairs == fetch.PAIRS == ["ETHUSDT", "SOLUSDT", "LTCUSDT"]
    assert days == fetch.BENCHMARK_DAYS == [f"2026-{m:02d}-01" for m in range(7, 13)]
    assert len(fetch.DAYS) == 10 and set(days) < set(fetch.DAYS)


# the command


def _all_there(monkeypatch, then):
    monkeypatch.setattr(benchmark, "absent", lambda root: [])
    monkeypatch.setattr(benchmark, "run", then)


def test_score_says_what_is_absent(tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["score", str(tmp_path), "--out", str(out)]) == 2
    said = capsys.readouterr().err
    assert "54 benchmark files" in said and "tickaudit fetch" in said
    assert "spot/daily/trades/ETHUSDT/ETHUSDT-trades-2026-07-01.zip" in said
    assert not out.exists()


def test_score_runs_the_defaults(tmp_path, capsys, monkeypatch):
    given = []
    _all_there(monkeypatch, lambda *args, **how: given.append((args, how)))
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    assert cli.main(["score", str(data), "--out", str(out), "--seed", "7"]) == 0
    assert given == [((data, out, 7), {})]
    assert str(out / "benchmark.md") in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure, status",
    [
        (KeyboardInterrupt(), 130),
        (audit.Refused("lightgbm is not installed"), 2),
        (ValueError("too short"), 1),
        (OSError(28, "No space left on device", "/somewhere/private"), 1),
    ],
)
def test_score_exit_statuses(tmp_path, capsys, monkeypatch, failure, status):
    def broken(*args):
        raise failure

    _all_there(monkeypatch, broken)
    (tmp_path / "data").mkdir()
    data, out = str(tmp_path / "data"), str(tmp_path / "o")
    assert cli.main(["score", data, "--out", out]) == status
    assert "/somewhere/private" not in capsys.readouterr().err


def test_score_guards_the_out_folder(tmp_path, capsys, monkeypatch):
    _all_there(monkeypatch, lambda *args: pytest.fail("must not run"))
    data = tmp_path / "data"
    (data / "spot").mkdir(parents=True)
    assert cli.main(["score", str(data), "--out", str(data / "out")]) == 2
    assert "inside the data folder" in capsys.readouterr().err
    (tmp_path / "file").write_text("")
    assert cli.main(["score", str(data), "--out", str(tmp_path / "file")]) == 2
    (tmp_path / "o" / "benchmark.md").mkdir(parents=True)
    assert cli.main(["score", str(data), "--out", str(tmp_path / "o")]) == 2
    assert cli.main(["score", str(data), "--seed", "-1"]) == 2
