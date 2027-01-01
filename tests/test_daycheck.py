"""The day check, and `audit --learn`: the detector's leads in a report."""

import contextlib
import csv
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_day, unix_only
from tickaudit import audit, cli, daycheck, detector, report, windows
from tickaudit.days import PairDay, read_day

DAYS = ["2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01"]
# Rows of 2026-07-01 given a price far off, with the quote amount left as it was, so
# that a rule flags them and the detector would rank them high.
DAMAGED = [2000, 4000, 6000]


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    """On small data LightGBM's threads cost far more than they save."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(detector.PARAMS, "num_threads", 1)
        patch.setitem(daycheck.PARAMS, "num_threads", 1)
        yield


def _trades(root, day, pair="AAAUSDT"):
    return root / "spot/daily/trades" / pair / f"{pair}-trades-{day}.csv"


def _damage(path, rows):
    lines = path.read_text().splitlines()
    for row in rows:
        fields = lines[row].split(",")
        fields[1] = f"{float(fields[1]) + 5:.8f}"
        lines[row] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _make(root, days, n=600, **how):
    for i, day in enumerate(days):
        make_day(root, day=day, n=n, seed=i, views=("trades",), **how)
    return root


def _budget(patch, budget):
    """Days this small would get one lead or none at one in 10,000."""
    real = detector.leads
    patch.setattr(detector, "leads", lambda s, e: real(s, e, budget=budget))


@pytest.fixture(scope="module")
def learned(tmp_path_factory, few_threads):
    """One `audit --learn` of two made-up days, with what was passed on the way.
    All three views are there, so that learning can be seen to read only the trades.
    """
    tmp = tmp_path_factory.mktemp("learned")
    data = tmp / "data"
    for i, day in enumerate(DAYS[:2]):
        make_day(data, day=day, n=11_000, seed=i, whole_day=True)
    _damage(_trades(data, DAYS[0]), DAMAGED)
    seen = {"data": data, "out": tmp / "out", "fits": []}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(detector, "TREES", 20)
        _budget(patch, 0.002)
        fit_folds = detector.fit_folds

        def recorded(days, clean):
            models = fit_folds(days, clean)
            seen["fits"].append((days, clean, models))
            return models

        patch.setattr(detector, "fit_folds", recorded)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            seen["status"] = cli.main(
                ["audit", str(data), "--out", str(seen["out"]), "--learn"]
            )
        seen["printed"] = printed.getvalue()
        seen["audits"] = audit.audit_folder(data)
    return seen


def test_changed_feed_stands_out(tmp_path):
    _make(tmp_path, DAYS, n=5000, whole_day=True)
    days = [read_day(tmp_path, "AAAUSDT", day) for day in DAYS]
    days[2].trades["qty"] *= 1000
    scores = daycheck.day_scores(days)
    assert list(scores.columns) == ["pair", "day", "auc", "top_features"]
    assert list(scores["day"]) == DAYS
    auc = dict(zip(scores["day"], scores["auc"]))
    assert auc.pop(DAYS[2]) > 0.95
    assert max(auc.values()) < 0.75
    top = scores["top_features"].iloc[2].split("; ")
    # A thousand times a size in thousandths is also a whole number.
    assert top[0] in ("median log size", "share of whole-number sizes") and len(top) == 3


def test_learn_needs_two_days(tmp_path, capsys):
    data = _make(tmp_path / "data", DAYS[:1])
    out = tmp_path / "out"
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 2
    assert (out / "ledger.csv").is_file() and (out / "rules.csv").is_file()
    assert not (out / "leads.csv").exists() and not (out / "days.csv").exists()
    printed = capsys.readouterr()
    assert "two days are needed" in printed.err and "audited is 1" in printed.err
    assert "Learning" not in printed.out
    assert "two days are needed" in (out / "summary.md").read_text()


def test_leads_are_not_flags(learned):
    assert learned["status"] == 0
    leads = _rows(learned["out"] / "leads.csv")
    assert list(leads[0]) == ["pair", "day", "row", "id", "score", "reasons"]
    flags = _rows(learned["out"] / "flags.csv")
    flagged = {
        (f["pair"], f["day"], row)
        for f in flags
        if f["status"] == "fail"
        for row in range(int(f["first_row"]), int(f["last_row"]) + 1)
    }
    assert {("AAAUSDT", DAYS[0], row) for row in DAMAGED} <= flagged
    assert not flagged & {(x["pair"], x["day"], int(x["row"])) for x in leads}


def _sentences(text):
    return re.split(r"(?<=[.!?])\s+|\n", text)


def test_wording(learned):
    summary = (learned["out"] / "summary.md").read_text()
    assert "## Leads from the learned detector" in summary and "## Day check" in summary
    assert "not proven to be wrong" in summary and "leads.csv" in summary
    assert "says nothing about the quality" in summary
    assert "Rows that a failed rule flagged are left out of the leads." in summary
    assert "None of them is a row" not in summary
    both = [s for s in _sentences(summary) if "lead" in s.lower() and "error" in s.lower()]
    assert not both


def test_the_terminal_says_how_many_leads_and_where(learned):
    leads = _rows(learned["out"] / "leads.csv")
    said = f"Leads (trades worth a look): {len(leads)}, in {learned['out'] / 'leads.csv'}"
    assert said in learned["printed"].splitlines()


def test_leads_follow_the_budget_of_each_day(learned):
    leads = pd.read_csv(learned["out"] / "leads.csv")
    for a in learned["audits"]:
        mine = leads[leads["day"] == a.day]
        assert len(mine) == int(0.002 * (~a.flagged).sum())
        assert mine["score"].is_monotonic_decreasing and mine["score"].max() <= 1
        ids = read_day(learned["data"], a.pair, a.day).trades["id"].to_numpy()
        assert list(mine["id"]) == list(ids[mine["row"]])


def test_one_set_of_models_trained_on_clean_rows(learned):
    assert len(learned["fits"]) == 1
    days, clean, _ = learned["fits"][0]
    assert all(d.aggs is None and d.candles is None for d in days)
    for day in days:
        expected = detector.clean_rows(day)
        assert np.array_equal(clean[day.pair, day.day], expected)


def test_reasons_are_the_largest_positive_shares_of_the_days_fold(learned):
    days, _, models = learned["fits"][0]
    leads = pd.read_csv(learned["out"] / "leads.csv")
    # Ranked among the rows that can be leads, by the models that did not see the day.
    eligible = {
        (a.pair, a.day): np.flatnonzero(~a.flagged) for a in learned["audits"]
    }
    scores = detector.score_folds(days, models, eligible)
    for day in days:
        mine = leads[leads["day"] == day.day]
        assert list(mine["score"]) == pytest.approx(
            list(scores[day.pair, day.day][mine["row"].to_numpy()])
        )
        fold = models[day.day]
        win = windows.take(day.trades, mine["row"].to_numpy())
        x, names = windows.features(win, detector.price_step(fold[0].steps, day))
        shares = sum(m.booster.predict(x, pred_contrib=True) for m in fold)[:, :-1]
        for reasons, values, share in zip(mine["reasons"], x, shares):
            said = [part.rsplit(" = ", 1) for part in reasons.split("; ")]
            top = [i for i in np.argsort(-share)[:3] if share[i] > 0]
            assert [name for name, _ in said] == [names[i] for i in top]
            for (name, value), i in zip(said, top):
                if name in YES_NO:
                    assert value == ("yes" if values[i] else "no")
                else:
                    assert float(value) == pytest.approx(float(values[i]), abs=0.006)


# The features that are true or false; "other rows on the same side" is a count.
YES_NO = {
    f"the trade {n} {side} is on the same side"
    for n in range(1, 9)
    for side in ("before", "after")
}


def test_only_the_flags_are_said_as_yes_or_no():
    frame = pd.DataFrame({"price": [1], "qty": [1], "maker": [True], "us": [1]})
    names = windows.features(windows.take(frame, np.array([0])), 1)[1]
    assert YES_NO < set(names) and "other rows on the same side" in names
    for name in names:
        expected = ("yes", "no") if name in YES_NO else ("1", "0")
        said = (audit._said(name, 1.0), audit._said(name, 0.0))
        assert said == (f"{name} = {expected[0]}", f"{name} = {expected[1]}")
    assert audit._said("other rows on the same side", 16.0).endswith(" = 16")


def test_only_positive_shares_are_reasons():
    class Booster:
        def predict(self, x, pred_contrib):
            shares = np.zeros((len(x), x.shape[1] + 1))
            shares[0, [3, 5]] = 1, -2
            shares[:, -1] = 99  # the base value is not a feature
            return shares

    frame = pd.DataFrame({"price": [1], "qty": [1], "maker": [True], "us": [1]})
    fold = [detector.Model(Booster(), {})]
    day = PairDay("AAAUSDT", DAYS[0], frame, None, None)
    names = windows.features(windows.take(frame, np.array([0])), 1)[1]
    assert audit._reasons(day, np.array([0, 0]), fold) == [f"{names[3]} = 0", ""]


def test_other_rows_can_be_made_eligible(learned, monkeypatch):
    monkeypatch.setattr(detector, "TREES", 5)
    _budget(monkeypatch, 1)
    only = np.zeros(11_000, bool)
    only[DAMAGED] = True
    eligible = {("AAAUSDT", DAYS[0]): only, ("AAAUSDT", DAYS[1]): np.zeros(11_000, bool)}
    leads, scores = audit.learn(learned["data"], learned["audits"], eligible)
    assert sorted(leads["row"]) == DAMAGED and set(leads["day"]) == {DAYS[0]}
    assert list(scores["day"]) == DAYS[:2]
    report.write(learned["audits"], learned["data"].parent / "other", leads, scores)
    summary = (learned["data"].parent / "other/summary.md").read_text()
    assert "Some of them are rows that a rule flagged" in summary
    assert "are left out of the leads" not in summary


def test_a_day_that_could_not_be_audited_takes_no_part(tmp_path, monkeypatch, capsys):
    data = _make(tmp_path / "data", DAYS[:3])
    _trades(data, DAYS[1]).write_text("")
    monkeypatch.setattr(detector, "TREES", 5)
    out = tmp_path / "out"
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 1
    assert [r["day"] for r in _rows(out / "days.csv")] == [DAYS[0], DAYS[2]]
    assert (out / "leads.csv").read_text() == "pair,day,row,id,score,reasons\n"
    summary = (out / "summary.md").read_text()
    assert "1 pair-day was not audited and took no part" in summary
    assert "a row that a rule flagged" not in summary and " them " not in summary
    assert "No leads." in summary and "| no score: " in summary
    printed = capsys.readouterr().out
    assert printed.count("Learning from 2 pair-days") == 1
    for text in (summary, printed):
        assert not [s for s in _sentences(text) if "lead" in s.lower() and "error" in s]

    _trades(data, DAYS[2]).write_text("")
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 2
    assert "audited is 1" in capsys.readouterr().err
    assert not (out / "leads.csv").exists() and not (out / "days.csv").exists()


def test_a_day_without_its_trades_file_does_not_touch_the_learning(tmp_path, monkeypatch):
    data = _make(tmp_path / "data", DAYS[:2], n=5000, whole_day=True)
    monkeypatch.setattr(detector, "TREES", 5)
    _budget(monkeypatch, 0.002)
    outs = [tmp_path / "whole", tmp_path / "lost"]
    statuses = []
    for out in outs:
        statuses.append(cli.main(["audit", str(data), "--out", str(out), "--learn"]))
        make_day(data, day=DAYS[2], n=5000, views=("aggTrades", "klines"))
    assert statuses == [0, 1]
    for name in ("leads.csv", "days.csv", "ledger.csv", "rules.csv", "flags.csv"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes()
    assert len(_rows(outs[0] / "leads.csv")) == 20
    summary = (outs[1] / "summary.md").read_text()
    assert f"aggregated trades or candles: AAAUSDT {DAYS[2]}." in summary


def test_nothing_left_to_learn_from_is_refused(tmp_path, capsys):
    data = _make(tmp_path / "data", DAYS[:2])
    for day in DAYS[:2]:
        _damage(_trades(data, day), range(600))
    out = tmp_path / "out"
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 2
    assert "no row that passes the rules" in capsys.readouterr().err
    assert "no row that passes" in (out / "summary.md").read_text()
    assert not (out / "leads.csv").exists()


def _sentences_with_both(text):
    return [
        s for s in _sentences(text) if "lead" in s.lower() and "error" in s.lower()
    ]


@pytest.mark.parametrize(
    "raised, kind, text",
    [(MemoryError("too much"), "MemoryError", "too much"),
     (RuntimeError("could not open /a/b"), "RuntimeError", "could not open /a/b"),
     (ValueError("bad value"), "ValueError", "bad value"),
     (FileNotFoundError(2, "No such file", "/a/b"), "FileNotFoundError", "No such file"),
     (OSError("cannot load it"), "OSError", "cannot load it")],
)
def test_learning_that_fails_leaves_the_rules_report(
    tmp_path, monkeypatch, capsys, raised, kind, text
):
    data = _make(tmp_path / "data", DAYS[:2])
    out = tmp_path / "out"

    def fails(root, audits):
        # What is on disk if the process is killed here.
        assert "had not finished" in (out / "summary.md").read_text()
        raise raised

    monkeypatch.setattr(audit, "learn", fails)
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 1
    err = capsys.readouterr().err
    assert err == f"tickaudit: the learned part did not finish: {kind}: {text}\n"
    summary = (out / "summary.md").read_text()
    # The summary may be passed on: only the kind of failure is in it.
    assert (
        "The learned part did not finish, so there are no leads and no day check. "
        f"Reason: {kind}.\n"
    ) in summary
    assert text not in summary and "had not finished" not in summary
    assert not _sentences_with_both(summary) and (out / "rules.csv").is_file()


def test_ctrl_c_while_learning_is_not_called_a_failure(tmp_path, monkeypatch, capsys):
    data = _make(tmp_path / "data", DAYS[:2])
    out = tmp_path / "out"

    def stopped(root, audits):
        raise KeyboardInterrupt

    monkeypatch.setattr(audit, "learn", stopped)
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 130
    assert capsys.readouterr().err == "tickaudit: stopped\n"
    assert "had not finished" in (out / "summary.md").read_text()


@pytest.mark.parametrize(
    "harm, reason",
    [
        ("unlink", "the trades file is no longer there"),
        pytest.param("chmod", "Permission denied", marks=unix_only),
    ],
)
def test_a_trades_file_lost_before_learning(
    tmp_path, monkeypatch, capsys, harm, reason
):
    data = _make(tmp_path / "data", DAYS[:2])
    path = _trades(data, DAYS[1])
    real = audit.learn

    def harmed(root, audits):
        path.unlink() if harm == "unlink" else path.chmod(0)
        return real(root, audits)

    monkeypatch.setattr(audit, "learn", harmed)
    out = tmp_path / "out"
    assert cli.main(["audit", str(data), "--out", str(out), "--learn"]) == 1
    err = capsys.readouterr().err
    name = f"AAAUSDT-trades-{DAYS[1]}."
    assert len(err.splitlines()) == 1 and name in err and reason in err
    assert str(tmp_path) not in err and "Traceback" not in err
    summary = (out / "summary.md").read_text()
    assert name in summary and reason in summary and str(tmp_path) not in summary


def _in_a_new_process(tmp_path, before, after):
    source = Path(__file__).parents[1] / "src"
    script = (
        f"import sys; sys.path.insert(0, {str(source)!r})\n{before}\n"
        "from tickaudit import cli\n"
        f"status = cli.main(['audit', 'data', '--out', 'out'{after[0]}])\n{after[1]}\n"
        "sys.exit(status)\n"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=tmp_path, capture_output=True,
        text=True, timeout=60,
    )


def test_a_plain_audit_loads_no_learning_library(tmp_path):
    _make(tmp_path / "data", DAYS[:2])
    check = (
        "heavy = {'lightgbm', 'sklearn', 'tickaudit.detector', 'tickaudit.daycheck'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )
    done = _in_a_new_process(tmp_path, "", ("", check))
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "[]"


@pytest.mark.parametrize(
    "module, package", [("lightgbm", "lightgbm"), ("sklearn", "scikit-learn")]
)
def test_a_missing_package_is_named(tmp_path, module, package):
    _make(tmp_path / "data", DAYS[:2])
    before = f"sys.modules[{module!r}] = None"
    done = _in_a_new_process(tmp_path, before, (", '--learn'", ""))
    assert done.returncode == 2, done.stderr
    assert f"install {package}" in done.stderr and "Traceback" not in done.stderr
    assert "libomp" not in done.stderr
    assert (tmp_path / "out/rules.csv").is_file()
    assert not (tmp_path / "out/leads.csv").exists()


@pytest.mark.parametrize("raised", ["OSError", "ImportError"])
@pytest.mark.parametrize(
    "module, package", [("lightgbm", "lightgbm"), ("sklearn", "scikit-learn")]
)
def test_a_package_that_cannot_be_loaded_is_named(tmp_path, module, package, raised):
    _make(tmp_path / "data", DAYS[:2])
    before = (
        "class Broken:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name == {module!r}:\n"
        f"            raise {raised}('dlopen(/a/b.so): Library not loaded')\n"
        "sys.meta_path.insert(0, Broken())"
    )
    done = _in_a_new_process(tmp_path, before, (", '--learn'", ""))
    assert done.returncode == 2, done.stderr
    said = done.stderr
    assert f"{package} is installed but could not be loaded" in said
    assert "reinstall" in said and "/a/b" not in said and "Traceback" not in said
    assert ("OpenMP" in said and "libomp" in said) == (package == "lightgbm")
    assert len(said.splitlines()) == 1
    assert "could not be loaded" in (tmp_path / "out/summary.md").read_text()


# the day check


def test_a_day_of_few_half_hours_is_never_all_held_out_at_once():
    def day(name, qty, minutes):
        return _day([(m, 100, qty, True, 1) for m in minutes], day=name)

    # Half-hours 0 and 5 would share a fold if folds went by the clock alone.
    few = day(DAYS[0], 50.0, [*range(30), *range(150, 180)])
    many = day(DAYS[1], 1.0, range(0, 1440, 2))
    assert daycheck.day_scores([few, many])["auc"].iloc[0] > 0.95


def _day(rows, pair="AAAUSDT", day=DAYS[0]):
    """A day from (minute, price, qty, maker, microsecond within the minute)."""
    minute, price, qty, maker, us = map(np.array, zip(*rows))
    frame = pd.DataFrame(
        {
            "price": price * 1_000_000,
            "qty": (qty * 10**8).astype(np.int64),
            "maker": maker,
            "us": 20_000 * 86_400_000_000 + minute * 60_000_000 + us,
        }
    )
    return PairDay(pair, day, frame, None, None)


def test_minutes():
    day = _day(
        [(0, 100, 1.0, False, 5), (0, 103, 2.5, True, 5), (0, 101, 0.5, True, 9),
         (7, 101, 3.0, False, 1)]
    )
    table = daycheck.minutes(day)
    assert list(table.index) == [0, 7]  # no row for a minute without trades
    logs = np.log([1.0, 2.5, 0.5])
    expected = [3, np.median(logs), logs.std(), 1.0 / 4.0, 3, 1 / 3, 1 / 3]
    assert list(table.iloc[0]) == pytest.approx(expected)
    assert list(table.iloc[1]) == pytest.approx([1, np.log(3), 0, 1, 0, 0, 1])
    assert daycheck.minutes(day, step=500_000).iloc[0]["price range, steps"] == 6


@pytest.mark.filterwarnings("error")
def test_a_size_of_zero_counts_as_one_unit():
    table = daycheck.minutes(_day([(0, 100, 0.0, True, 1), (1, 100, 2.0, True, 1)]))
    assert table["median log size"].iloc[0] == pytest.approx(np.log(1e-8))


def test_the_price_step_is_the_pairs_smallest(monkeypatch):
    coarse = _day([(m, 100 * (1 + m % 3), 1.0, True, 1) for m in range(90)])
    fine = _day([(m, 100 + m % 3, 1.0, True, 1) for m in range(90)], day=DAYS[1])
    other = _day([(m, 1000 * (1 + m % 3), 1.0, True, 1) for m in range(90)], "BBBUSDT")
    seen = []
    real = daycheck.minutes
    monkeypatch.setattr(
        daycheck, "minutes", lambda d, step: seen.append((d.pair, step)) or real(d, step)
    )
    daycheck.day_scores([coarse, fine, other])
    assert seen == [("AAAUSDT", 1_000_000)] * 2 + [("BBBUSDT", 1_000_000_000)]


def test_whole_half_hours_are_held_out_together(monkeypatch):
    def numbered(day, step):
        """Features that say which half-hour, pair and minute a row came from."""
        at = np.arange(0, 1440 if day.day == DAYS[0] else 720, 3)
        return pd.DataFrame({"half": at // 30, "at": at}, index=at)

    trained, scored = [], []
    real = daycheck.lightgbm.train

    def train(params, data, num_boost_round):
        booster = real(params, data, num_boost_round)
        trained.append(set(data.data[:, 0]))
        predict = booster.predict
        booster.predict = lambda x: scored.append(set(x[:, 0])) or predict(x)
        return booster

    monkeypatch.setattr(daycheck, "minutes", numbered)
    monkeypatch.setattr(daycheck.lightgbm, "train", train)
    days = [_day([(0, 100, 1.0, True, 1)], day=d) for d in DAYS[:2]]
    daycheck.day_scores(days)
    assert len(trained) == len(scored) == 10
    for held, seen in zip(scored, trained):
        assert not held & seen and held | seen == set(range(48))
    for one_day in (scored[:5], scored[5:]):
        assert sorted(h for fold in one_day for h in fold) == list(range(48))
        # Neighbouring half-hours of the scored day never share a fold.
        assert not any(h + 1 in fold for fold in scored[:5] for h in fold)


def test_the_features_named_are_those_with_the_most_gain_in_all_folds(monkeypatch):
    # By fold, the gain of features a, b, c, d; splits would give another order.
    gains = [[0, 0, 9, 0], [0, 5, 9, 0], [0, 5, 0, 0], [0, 0, 0, 0], [3, 0, 0, 1]]
    trained = []

    class Booster:
        def __init__(self, fold):
            self.fold = fold

        def predict(self, x):
            return np.zeros(len(x))

        def feature_importance(self, kind="split"):
            return np.array(gains[self.fold] if kind == "gain" else [9, 1, 2, 8.0])

    def train(params, data, num_boost_round):
        trained.append(Booster(len(trained) % 5))
        return trained[-1]

    def table(day, step):
        at = np.arange(0, 1440, 3)
        return pd.DataFrame(dict.fromkeys("abcd", at), index=at)

    monkeypatch.setattr(daycheck, "minutes", table)
    monkeypatch.setattr(daycheck.lightgbm, "train", train)
    days = [_day([(0, 100, 1.0, True, 1)], day=d) for d in DAYS[:2]]
    assert list(daycheck.day_scores(days)["top_features"]) == ["c; b; a"] * 2


def _random_day(seed, name, minutes, size=1.0):
    """Three trades a minute, of random price and size."""
    rng = np.random.default_rng(seed)
    n = 3 * len(minutes)
    price = 100 + rng.integers(-3, 4, n)
    qty = size * rng.integers(1, 5001, n) / 1000
    rows = zip(np.repeat(minutes, 3), price, qty, rng.integers(0, 2, n) == 1,
               np.arange(n) % 3)
    return _day(list(rows), day=name)


def test_a_short_day_like_the_other_scores_near_a_half():
    short, full = range(0, 60), range(0, 1440, 2)
    found = [
        daycheck.day_scores(
            [_random_day(2 * i, DAYS[0], short), _random_day(2 * i + 1, DAYS[1], full)]
        )["auc"].iloc[0]
        for i in range(4)
    ]
    # Pooled over the folds these come out near 0.2.
    assert 0.4 < np.mean(found) < 0.6, found


def test_a_short_day_that_differs_still_stands_out():
    short = _random_day(0, DAYS[0], range(0, 60), size=10.0)
    full = _random_day(1, DAYS[1], range(0, 1440, 2))
    assert daycheck.day_scores([short, full])["auc"].iloc[0] > 0.9


def test_minutes_that_never_share_a_fold_give_no_score():
    # The other day's trades are in half-hours that go to folds the first has not.
    days = [
        _day([(m, 100, 1.0, True, 1) for m in (0, 30)], day=DAYS[0]),
        _day([(m, 100, 1.0, True, 1) for m in (60, 90)], day=DAYS[1]),
    ]
    scores = daycheck.day_scores(days)
    assert np.isnan(scores["auc"].iloc[0])
    assert scores.attrs["why"][("AAAUSDT", DAYS[0])] == "there are too few minutes to compare"


def test_the_score_is_pairs_won_over_pairs_inside_the_folds(monkeypatch):
    class Booster:
        def predict(self, x):
            return x[:, 0]  # a minute's own value is its score

        def feature_importance(self, kind):
            return np.ones(1)

    def table(day, step):
        if day.day == DAYS[0]:  # one minute in one fold, three in the next
            return pd.DataFrame({"a": [5, 0, 0, 0]}, index=[0, 30, 31, 32])
        return pd.DataFrame({"a": [1, 1, 9, 9, 9]}, index=[1, 33, 60, 90, 120])

    monkeypatch.setattr(daycheck, "minutes", table)
    monkeypatch.setattr(daycheck.lightgbm, "train", lambda *a, **k: Booster())
    monkeypatch.setattr(daycheck, "MIN_PAIRS", 1)  # four pairs, to count by hand
    days = [_day([(0, 100, 1.0, True, 1)], day=d) for d in DAYS[:2]]
    # Fold 0 wins its one pair and fold 1 none of its three.
    assert daycheck.day_scores(days)["auc"].iloc[0] == 0.25


@pytest.mark.parametrize(
    "first, second, given",
    [(30, (30, 30), True),  # 1,800 pairs: two full half-hours of each day
     (25, (20, 20), True),  # 1,000
     (25, (20, 19), False)],  # 975
)
def test_a_score_needs_a_thousand_pairs_of_minutes(first, second, given):
    def day(name, one, two):
        minutes = [*range(one), *range(30, 30 + two)]
        return _day([(m, 100, 1.0, True, 1) for m in minutes], day=name)

    scores = daycheck.day_scores([day(DAYS[0], first, first), day(DAYS[1], *second)])
    if given:
        assert list(scores["auc"]) == [0.5, 0.5] and not scores.attrs["why"]
    else:
        assert scores["auc"].isna().all()
        assert set(scores.attrs["why"].values()) == {"there are too few minutes to compare"}


def test_only_the_pairs_own_days_are_compared():
    def days(pair, qty):
        return [
            _day([(m, 100 + m % 2, qty * (1 + m % 3), True, 1) for m in range(0, 1440, 2)],
                 pair, day)
            for day in DAYS[:2]
        ]

    alone = days("AAAUSDT", 1.0)
    together = daycheck.day_scores(alone + days("BBBUSDT", 500.0))
    pd.testing.assert_frame_equal(together.iloc[:2], daycheck.day_scores(alone))
    assert (together["auc"] == 0.5).all() and (together["top_features"] == "").all()


def test_days_that_cannot_be_scored_say_why(tmp_path):
    def day(pair, name, minutes):
        return _day([(m, 100, 1.0, True, 1) for m in minutes], pair, name)

    days = [
        day("ONE", DAYS[0], range(0, 600, 5)),
        day("SHORT", DAYS[0], range(20)),
        day("SHORT", DAYS[1], range(0, 600, 5)),
        day("THIN", DAYS[0], range(0, 600, 5)),
        day("THIN", DAYS[1], range(5)),
    ]
    scores = daycheck.day_scores(days)
    auc = {(p, d): a for p, d, a in zip(scores["pair"], scores["day"], scores["auc"])}
    why = scores.attrs["why"]
    assert all(np.isnan(auc[key]) for key in why)
    assert why == {
        ("ONE", DAYS[0]): "the pair has no other day here",
        ("SHORT", DAYS[0]): "its trades fall in fewer than two half-hours",
        ("SHORT", DAYS[1]): "the pair's other days have trades in too few half-hours",
        ("THIN", DAYS[0]): "the pair's other days have trades in too few half-hours",
        ("THIN", DAYS[1]): "its trades fall in fewer than two half-hours",
    }
    report.write([], tmp_path, day_scores=scores)
    summary = (tmp_path / "summary.md").read_text()
    for (pair, name), reason in why.items():
        assert f"| {pair} | {name} | no score: {reason} |" in summary
