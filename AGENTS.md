# tickaudit

Audits files of exchange trades. The design is `docs/build-record/design.md`; the plan is beside it.

## Runtime

Python 3.11 or later; dependencies are declared in `pyproject.toml`.

## Commands

Installed, the kit is `tickaudit`; from the repository without installing, `PYTHONPATH=src python -m tickaudit.cli`.

    tickaudit fetch [--root DIR]        download the benchmark days (default data/binance-vision)
    tickaudit audit DIR [--out DIR]     audit every pair-day in DIR (default out: reports)
    tickaudit audit DIR --learn         the same, then add the detector's leads and day scores

Exit status 0: the work was done, whatever the rules found. 1: a pair-day could not be read or audited, the report could not be written, learning failed, or a download failed. 2: wrong use, including a trades folder that cannot be listed and an --out that cannot be written; also `--learn` refused (fewer than two days, nothing to learn from, or LightGBM or scikit-learn missing or unable to load; the rules' files are still written). 130: stopped by Ctrl-C.

## Tests

From the repository root, without installing the package:

    python -m pytest tests -q -p no:cacheprovider

Unit tests build tiny made-up days in `tmp_path` (`tests/conftest.py`, `make_day`) and run offline.

## Data

Real files are read from the folder named by the environment variable `TICKAUDIT_DATA`, in Binance's own layout (design section 4). Treat it as read-only. No raw file, extract or trained model is committed.

## Layout

- `src/tickaudit/units.py`: exact numbers, `int64` in units of 1e-8
- `src/tickaudit/days.py`: finding and reading pair-days
- `src/tickaudit/result.py`, `rules.py`, `crossfile.py`: the result type and the eleven rules
- `src/tickaudit/audit.py`, `report.py`: running an audit and writing it
- `src/tickaudit/cli.py`, `fetch.py`: the commands and the download
- `src/tickaudit/faults.py`: the 18 kinds of known fault, planting them in copies of days, and the truth file
- `src/tickaudit/windows.py`: features of a window of 17 trades, and the generic random edits
- `src/tickaudit/detector.py`: the learned detector and its two baselines
- `src/tickaudit/daycheck.py`: whether a day of a pair can be told from its other days; with `detector.py`, the only importer of LightGBM and scikit-learn, and both are loaded only for `--learn`
- `tests/`: tests and the made-up day builder
- `docs/build-record/`: design, plan and reviews
