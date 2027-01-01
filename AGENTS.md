# tickaudit

Audits files of exchange trades. The design is `docs/build-record/design.md`; the plan is beside it.

## Runtime

Python 3.11 or later; dependencies are declared in `pyproject.toml`. `serve` alone needs the `mcp` package, version 2: `pip install "mcp>=2,<3"`. Without it the other commands work and do not load it.

## Commands

Installed, the kit is `tickaudit`; from the repository without installing, `PYTHONPATH=src python -m tickaudit.cli`.

    tickaudit fetch [--root DIR]        download the benchmark days (default data/binance-vision)
    tickaudit audit DIR [--out DIR]     audit every pair-day in DIR (default out: reports)
    tickaudit audit DIR --learn         the same, then add the detector's leads and day scores
    tickaudit score DIR [--out DIR] [--seed N]
                                        the benchmark: plant faults in copies of the six
                                        benchmark days in DIR and write benchmark.md and
                                        benchmark.json (default out: reports); about an hour
    tickaudit serve --data DIR --reports DIR
                                        serve audits of --data to AI agents over MCP on
                                        standard input and output; reports go in
                                        --reports, one folder each (audit-001, ...)

Exit status 0: the work was done, whatever the rules found. 1: a pair-day could not be read or audited, or has other files and no trades file (it is named in the summary and not audited); the report could not be written; learning or the benchmark failed, or a download failed. 2: wrong use, including a data folder without any trades file, a folder of it that cannot be listed and an --out that cannot be written; also `--learn` refused (fewer than two days, nothing to learn from, or LightGBM or scikit-learn missing or unable to load; the rules' files are still written), and `score` with a benchmark file absent or one of those libraries missing; `serve` without `mcp`, with no pair-day in --data, or with a --reports that is inside --data or cannot be written. `serve` exits 0 when its input is closed (an audit under way is finished first). 130: stopped by Ctrl-C.

## Tests

From the repository root, without installing the package:

    python -m pytest tests -q -p no:cacheprovider

Unit tests build tiny made-up days in `tmp_path` (`tests/conftest.py`, `make_day`) and run offline.

## Data

Real files are read from the folder given to a command, in Binance's own layout (design section 4). Treat it as read-only. No raw file, extract or trained model is committed.

## Layout

- `src/tickaudit/units.py`: the units, `int64` of 1e-8 for amounts and of microseconds for times
- `src/tickaudit/days.py`: finding and reading pair-days
- `src/tickaudit/result.py`, `rules.py`, `crossfile.py`: the result type and the eleven rules
- `src/tickaudit/audit.py`, `report.py`: running an audit and writing it
- `src/tickaudit/cli.py`, `fetch.py`: the commands and the download
- `src/tickaudit/faults.py`: the 18 kinds of known fault, planting them in copies of days, and the truth file
- `src/tickaudit/windows.py`: features of a window of 17 trades, and the generic random edits
- `src/tickaudit/detector.py`: the learned detector and its two baselines
- `src/tickaudit/daycheck.py`: whether a day of a pair can be told from its other days; with `detector.py`, the only user of LightGBM and scikit-learn (`benchmark.py` also reads their versions), and both are loaded only for `--learn` and `score`
- `src/tickaudit/benchmark.py`: `score`; what counts as caught, false alarms and the table. Its copy with faults lives in a temporary folder inside --out and is removed at the end
- `src/tickaudit/server.py`: the five tools for AI agents; the only user of `mcp`
- `README.md`: for a reader from outside. The block between its two markers is `docs/benchmark/benchmark.md`, unchanged
- `DATA-LICENCE.md`: the licence of the tables and numbers; `LICENSE` is the code's
- `tests/`: tests, the made-up day builder and `slow.py`, a second way of ranking scores. `test_repository.py` holds the README to `benchmark.json` and the code. Its search for raw files, models, home folders and private names is a check before a push, not a proof: it runs only where `TICKAUDIT_PRIVATE_WORDS` points to a file outside the repository with the names to look for, one to a line
- `docs/benchmark/`: the tables of the one scored run (24 December 2026, seed 0), written by `score`; never edit them by hand
- `docs/images/`: the README's chart, light and dark; `test_repository.py` holds its numbers and bars to `benchmark.json`. `preview.png` is the picture shown where the page is shared
- `.github/workflows/tests.yml`: the tests on Linux and Windows, at every push. The few that need Unix permissions or Ctrl-C (`unix_only`, `lock`) are skipped on Windows
- `docs/build-record/`: design, plan, what the reviews caught (`reviews.md`) and how the published numbers were checked (`numbers.md`)
