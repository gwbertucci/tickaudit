"""What the repository says about itself is true, and nothing is in it that must stay out.

The second half is a check before a push, for whoever publishes: a user's own copy may hold
data, reports and settings that have no place in the repository. It runs only where
TICKAUDIT_PRIVATE_WORDS names a file, kept elsewhere, with the private words to look for,
one to a line. Git is not asked: the files are those on disk, without the folders that
.gitignore names.
"""

import asyncio
import fnmatch
import json
import os
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from tickaudit import benchmark, cli, fetch, report
from tickaudit.crossfile import CROSS
from tickaudit.rules import SINGLE

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "docs").is_dir():
    pytest.skip("the repository's own files are not here", allow_module_level=True)

START, END = "<!-- benchmark:start -->", "<!-- benchmark:end -->"
COUNT = "zero one two three four five six seven eight nine ten eleven".split()

# Numbers of the README that no file here can prove, with where each comes from. Most are
# also in docs/build-record/numbers.md.
STATED = {
    "in the damaged copies 1,838 of every 10,000 undamaged rows": "two counts of the repeat run's flags",
    "On a laptop with 11 cores and 18 GB": "the computer of the runs",
    "took 17 minutes, with at most 6.4 GB in the largest process":
        "the runs of `audit --learn` on the whole download",
    "4,542 leads, about one per 10,000 rows":
        "the runs of `audit --learn` on the whole download",
    "the crash of 10 October 2025": "the look through the leads",
    "eight bursts of about $8 million each": "the look through the leads",
    "the benchmark took 40 minutes": "the clock of the scored run",
    "about 1.3 GB": "the sizes of the copies that `score` keeps while it runs",
    "about 650 MB": "the sizes of the files that fetch downloads",
    "45,586,673 trades in all": "the audit of the real files",
    "more than two and a half hours on 2023-03-24": "the audit of the real files",
    "152 minutes, for 80 of which the candle files have no candle and for 72 an empty one":
        "the audit of the real files",
    "its 18 planted faults, each within four rows": "the trial with agents",
    "from 79% to 2%": "the review of the detector",
    "leads instead, about one per 10,000 rows": "the detector's setting",
    "about one lead per 10,000 rows too": "the detector's setting",
    "SHA-256": "a name",
    "CC BY-NC-SA 4.0": "a name",
}

FORBIDDEN = {
    # raw files and extracts
    ".zip", ".gz", ".csv", ".parquet", ".feather", ".arrow", ".npy", ".npz",
    # trained models
    ".pkl", ".pickle", ".joblib", ".onnx", ".pt", ".pth", ".h5", ".ubj", ".lgb", ".model",
}
# The same under another name: a zip, a gzip, a Parquet file, a pickle, a LightGBM model
# saved as text.
FORBIDDEN_STARTS = (b"PK\x03\x04", b"\x1f\x8b", b"PAR1", b"\x80\x04", b"tree\nversion=")
# A real trade's id, of seven to twelve digits, and two amounts with eight decimals. The
# made-up trades of the tests have short ids.
RAW_TRADE = re.compile(
    r"(?<![\d.])\d{7,12}" + 2 * r"[\"']?[,;|\t ]+[\"']?\d+\.\d{8}" + r"(?!\d)"
)


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _result() -> dict:
    return json.loads(_text("docs/benchmark/benchmark.json"))


def _left_out(folder: Path) -> bool:
    """Whether .gitignore names this folder, or it is an environment made here."""
    where = folder.relative_to(ROOT).as_posix()
    listed = ROOT / ".gitignore"  # may be lost where a copy leaves out hidden files
    for pattern in _text(".gitignore").splitlines() if listed.is_file() else ():
        if pattern.startswith("/") and pattern.strip("/") == where:
            return True
        if pattern.endswith("/") and fnmatch.fnmatch(folder.name, pattern[:-1]):
            return True
    own = folder / ".gitignore"
    if own.is_file() and "*" in own.read_text(encoding="utf-8").split():
        return True
    return (folder / "pyvenv.cfg").is_file()


def _files() -> dict[str, Path]:
    """Every file by its place in the repository. A link counts as a file."""
    found = {}
    for here, folders, names in os.walk(ROOT):
        links = [n for n in folders if (Path(here) / n).is_symlink()]
        folders[:] = [
            n for n in folders
            if n != ".git" and n not in links and not _left_out(Path(here) / n)
        ]
        for name in [*names, *links]:
            if name != ".git":  # a file, in a second working copy
                path = Path(here) / name
                found[path.relative_to(ROOT).as_posix()] = path
    return found


def _places(pattern: re.Pattern) -> list[str]:
    """The files and lines where `pattern` is found; not the words, which a log may show."""
    places = []
    for name, path in _files().items():
        if pattern.search(name):
            places.append(f"the name of a file in {Path(name).parent.as_posix()}/")
        if path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", errors="replace")
        for hit in pattern.finditer(text):
            places.append(f"{name}:{text.count(chr(10), 0, hit.start()) + 1}")
    return places


def _percent(caught: int, planted: int) -> str:
    return f"{100 * caught / planted:.0f}"


def _computed(result: dict) -> list[str]:
    """The README's passages with numbers, as benchmark.json and the code give them."""
    kinds, alarms = result["kinds"], result["false_alarms_per_10000"]
    leads = result["leads_file"]
    pairs, days = len(result["pairs"]), len(result["days"])
    planted = len(kinds) * pairs * days * result["faults_per_kind_and_pair_day"]
    assert planted == leads["faults"]

    def total(column: str) -> str:
        cells = [kind["columns"][column] for kind in kinds.values()]
        assert sum(cell["planted"] for cell in cells) == planted
        return _percent(sum(cell["caught"] for cell in cells), planted)

    def rate(kind: str, column: str) -> str:
        cell = kinds[kind]["columns"][column]
        return _percent(cell["caught"], cell["planted"])

    def rates(column: str, *names: str) -> str:
        *most, last = (rate(name, column) for name in names)
        return f"{', '.join(most)} and {last}"

    methods = {
        f"Single-file rules: {COUNT[len(SINGLE)]} exact checks that need only the "
        "trades file": "rules_single",
        "Detector: a model trained on random damage": "detector",
        "Single-file rules and detector together": "rules_and_detector",
        f"Cross-file rules: {COUNT[len(CROSS)]} exact checks of the trades file against "
        "two other files": "rules_cross",
        "Robust z-score, for comparison: how unusual a price change is for the day":
            "robust_z",
        "Isolation forest, for comparison: a standard method for finding outliers":
            "isolation_forest",
    }
    alarm = {column: f"{alarms[column]:.2f}" for column in methods.values()}
    alarm["rules_cross"] += " on undamaged files, 1,838 in the damaged copies"
    table = [
        f"| {label} | {total(column)}% | {alarm[column]} |"
        for label, column in methods.items()
    ]
    # The second table: the kinds that the single-file rules mostly miss.
    hard = [k for k in kinds if kinds[k]["columns"]["rules_single"]["rate"] < 1 / 3]
    hard.sort(key=lambda k: -kinds[k]["columns"]["detector"]["caught"])
    by_kind = [
        " | ".join(
            [f"| {kinds[name]['words']}"]
            + [
                rate(name, column)
                for column in ("rules_single", "detector", "detector_unseen", "robust_z")
            ]
        )
        + " |"
        for name in hard
    ]
    first = ("price_offset", "side_flip", "price_nudge")
    assert tuple(hard[:3]) == first
    assert rates("rules_single", *first) == "0, 0 and 0"
    gross = ("price_scale", "price_special", "price_qty_swap")
    for column in ("detector", "robust_z"):
        assert rates(column, *gross) == "100, 100 and 100"
    exact = ("qty_zero", "quote_wrong", "deleted", "duplicated")
    for name in exact:
        assert rate(name, "rules_single") == "100"
    assert {*kinds} - {*hard, *exact, "time_shift"} == {*gross}
    assert rate("time_shift", "rules_single") == rate("time_shift", "rules_and_detector")
    for name in ("foreign_rows", "replay", "price_coarse"):  # where the z-score is better
        assert int(rate(name, "robust_z")) > int(rate(name, "detector"))
    scored = ("detector", "robust_z", "isolation_forest")
    assert max(alarms[column] for column in scored) <= 1
    untouched = [day["auc"] for day in result["day_check"] if not day["changed"]]
    python = tomllib.loads(_text("pyproject.toml"))["project"]["requires-python"]
    workflow = _text(".github/workflows/tests.yml")
    *versions, newest = re.findall(r"[\d.]+", re.search(r"python-version: (\[.*\])", workflow)[1])
    away = _percent(leads["away_from_faults"], leads["leads"])
    by_ids = sum(
        kinds[kind]["columns"]["rules_single"]["caught"]
        for kind in ("deleted", "duplicated")
    )
    return [
        f"{COUNT[len(SINGLE) + len(CROSS)].capitalize()} exact rules",
        f"a benchmark of {planted:,} faults",
        f"From the trades file alone, rules and detector together catch "
        f"{total('rules_and_detector')}% of planted faults. Exact rules alone catch "
        f"{total('rules_single')}%, the detector alone {total('detector')}%, a robust "
        f"z-score {total('robust_z')}% and an isolation forest "
        f"{total('isolation_forest')}%. With two more files from the exchange, exact rules "
        f"catch {total('rules_cross')}%.",
        f"Faults of {len(kinds)} kinds, {result['faults_per_kind_and_pair_day']} of each "
        "per file",
        f"{COUNT[pairs]} crypto pairs ({', '.join(fetch.PAIRS)}) on {COUNT[days]} days "
        "of 2026",
        "| Method | Planted faults caught | False alarms per 10,000 rows |",
        *table,
        "at most one in 10,000 undamaged rows",
        f"the {COUNT[len(hard)]} kinds of which the single-file rules catch less than a "
        "third",
        "| Kind of fault | Single-file rules | Detector | Detector, trained without edits "
        "like it | Robust z-score |",
        *by_kind,
        f"{rates('detector', *first)}% in the first three rows, against 0 for the "
        "single-file rules",
        f"it finds {rates('detector_unseen', *first)}%",
        f"averages {COUNT[result['refit_seeds']]} training runs, not "
        f"{COUNT[result['model_seeds']]}",
        f"{COUNT[len(kinds) - len(hard)]} kinds",
        f"{rate('time_shift', 'rules_single')}% of the shifted times",
        f"On the remaining {COUNT[len(gross)]} kinds (a price ten times off, a price such "
        "as zero, price and quantity exchanged) it reaches 100%, but so does the z-score "
        "alone",
        f"held {_percent(leads['held'], planted)}% of the faults",
        f"{leads['away_from_faults']:,} of its {leads['leads']:,} leads ({away}%) were "
        "more than eight rows from any",
        f"at most {_percent(leads['most'], planted)}% could have had one",
        f"{_percent(by_ids, planted)} of the {total('rules_single')} points of the "
        "single-file rules",
        f"the rules' {alarms['rules_single']:.2f} false alarms",
        f"scored {min(untouched):.2f} to {max(untouched):.2f}, where 1 means",
        f"At most {_percent(leads['most'], planted)}% could have been caught, on average",
        f"Python {python.removeprefix('>=')} or later",
        f"tested on Linux and Windows with Python {', '.join(versions)} and {newest}",
        f"{len(fetch.PAIRS) * len(fetch.DAYS)} pair-days",
        f"{COUNT[len(fetch.DAYS)]} dates from {min(fetch.DAYS)} to {max(fetch.DAYS)}",
        f"None of the {len(SINGLE) + len(CROSS)} rules was broken",
        "some things are still not checked: "
        + report.UNCHECKED.replace(", or ", ", and "),
        cli.EXIT_STATUS,
    ]


def _prose(readme: str) -> str:
    """The README without its folded block, its code and the targets of its links."""
    for pattern in (
        r"<details>.*?</details>", r"^```.*?^```$", r"(?<=\])\([^)]*\)", r"`[^`\n]*`",
    ):
        readme = re.sub(pattern, "", readme, flags=re.S | re.M)
    return readme


def test_readme_table_is_generated():
    page = _text("docs/benchmark/benchmark.md")
    assert page == benchmark._markdown(_result())
    readme = _text("README.md")
    assert readme.count(START) == readme.count(END) == 1
    # Without the empty lines GitHub would show the table as plain text.
    assert f"</summary>\n\n{START}\n\n{page}\n{END}\n\n</details>\n" in readme


def test_readme_numbers_are_true():
    prose = _prose(_text("README.md"))
    passages = [*_computed(_result()), *STATED]
    assert [p for p in passages if p not in prose] == [], "not so in the README"
    for passage in sorted(passages, key=len, reverse=True):
        prose = prose.replace(passage, "")
    # A heading of a table has no number, but says what the numbers under it are.
    left = [x for x in prose.splitlines() if re.search(r"\d|^\|(?! ---)", x)]
    assert left == [], "numbers or headings that nothing here checks or names as unchecked"


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_picture_shows_the_results(theme):
    kinds = _result()["kinds"].values()
    columns = ["isolation_forest", "robust_z", "rules_single", "detector",
               "rules_and_detector", "rules_cross"]
    shares = []
    for column in columns:
        cells = [kind["columns"][column] for kind in kinds]
        shares.append(sum(c["caught"] for c in cells) / sum(c["planted"] for c in cells))
    picture = _text(f"docs/images/faults-caught-{theme}.svg")
    beside = re.findall(r">(\d+)%</text>", picture)
    assert beside == [f"{100 * share:.0f}" for share in shares]
    # A bar is a straight side and a rounded end of four; the last is all of the width.
    lengths = [float(side) + 4 for side in re.findall(r"h([\d.]+)a4 4", picture)]
    assert lengths == pytest.approx([lengths[-1] * share for share in shares], abs=0.1)


def test_readme_names_what_there_is(tmp_path):
    readme = _text("README.md")
    assert tomllib.loads(_text("pyproject.toml"))["project"]["readme"] == "README.md"
    blocks = re.findall(r"^```\n(.*?)^```$", readme, re.S | re.M)
    lines = [shlex.split(x, comments=True) for x in "".join(blocks).splitlines()]
    given = [words[1:] for words in lines if words[:1] == ["tickaudit"]]
    used = {cli._parser().parse_args(words).command for words in given}
    assert used == {"fetch", "audit", "score"}  # `serve` is in the configuration below
    config = json.loads(re.search(r"^```json\n(.*?)^```$", readme, re.S | re.M)[1])
    client = config["mcpServers"]["tickaudit"]
    assert client["command"] == "tickaudit"
    assert cli._parser().parse_args(client["args"]).command == "serve"
    pytest.importorskip("mcp")
    from tickaudit import server

    tools = asyncio.run(server.build(tmp_path, tmp_path).list_tools())
    assert re.findall(r"^- `(\w+)`: ", readme, re.M) == [tool.name for tool in tools]


def _is_there(place: Path) -> bool:
    """Whether the repository has `place`, in these very letters: GitHub minds capitals."""
    here = ROOT
    for part in place.parts:
        if not here.is_dir() or part not in os.listdir(here):
            return False
        here = here / part
        if here.is_dir() and _left_out(here):
            return False
    return True


def test_links_lead_to_files_of_the_repository():
    broken = []
    # By name at the top, where a user may keep notes of their own.
    pages = [ROOT / name for name in ("README.md", "DATA-LICENCE.md", "AGENTS.md")]
    for page in [*pages, *(ROOT / "docs").rglob("*.md")]:
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"(?:\]\(|(?:href|src)=\")([^)\s\"]+)", text):
            if re.match(r"https?:|mailto:|#", target):
                continue
            folder = page.parent.relative_to(ROOT)
            place = Path(os.path.normpath(folder / target.partition("#")[0]))
            if not _is_there(place):
                broken.append(f"{page.relative_to(ROOT).as_posix()}: {target}")
    assert broken == []


@pytest.fixture
def private_words() -> list[str]:
    listed = os.environ.get("TICKAUDIT_PRIVATE_WORDS")
    if not listed:
        pytest.skip("a check before a push: TICKAUDIT_PRIVATE_WORDS names no file of words")
    words = [w for w in Path(listed).read_text(encoding="utf-8").splitlines() if w.strip()]
    assert words, "the file of private words is empty"
    return words


def test_nothing_forbidden_is_tracked(private_words):
    wrong = []
    for name, path in _files().items():
        if path.is_symlink():
            wrong.append(f"{name}: a link")
            continue
        with open(path, "rb") as handle:
            start = handle.read(16)
        if path.suffix.lower() in FORBIDDEN or start.startswith(FORBIDDEN_STARTS):
            wrong.append(f"{name}: a raw file, an extract or a model")
        elif path.stat().st_size > 1_000_000:
            wrong.append(f"{name}: above 1 MB")
    assert wrong == []
    assert _places(RAW_TRADE) == [], "lines that look like raw trades"


def test_no_path_of_a_home_folder(private_words):
    assert _places(re.compile(r"/(?:Users|home)/\w|[A-Z]:\\Users\\\w")) == []


def test_no_private_names(private_words):
    # Whole words, in any letter case; the parts of a name may be on two lines.
    each = (r"[\s_-]+".join(map(re.escape, word.split())) for word in private_words)
    private = re.compile(rf"(?<![^\W_])(?:{'|'.join(each)})(?![^\W_])", re.IGNORECASE)
    assert _places(private) == []
