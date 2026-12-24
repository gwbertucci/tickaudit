# tickaudit 0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tested command-line kit that audits Binance spot trade files with exact rules and a learned detector, scores both on real days with planted faults, and serves its reports to AI agents.

**Architecture:** A reader turns each pair-day into integer tables. Rules and the detector work on those tables and return row spans; one report writer turns spans into files. The benchmark writes a faulted copy of real days in the same layout and runs the ordinary audit on it, so it scores the code a user runs.

**Tech Stack:** Python 3.11+, numpy, pandas, pyarrow, scikit-learn, LightGBM, `mcp` 2.x (optional extra), pytest.

**Spec:** `docs/build-record/design.md`

## Global Constraints

- Prices, quantities and amounts are `int64` in units of 1e-8. Comparisons between files are exact; no tolerance.
- Rule statuses are exactly `pass`, `fail`, `listed`, `missing`. Never a bare boolean.
- Detector output is called a **lead**, never an error, in code, files and text.
- The detector's inputs hold no rule result, absolute price, pair name or date.
- Every catch rate is printed beside its false-alarm rate.
- No raw file, extract of one, or trained model in the repository. Unit tests build tiny made-up files in `tmp_path`, and all run offline.
- Benchmark days: 2026-07-01, 08-01, 09-01, 10-01, 11-01, 12-01; pairs ETHUSDT, SOLUSDT, LTCUSDT. Other known days: 2023-03-24, 2024-12-31, 2025-01-01, 2025-10-10.
- Alert budget 1 per 10,000. Window 17 trades. Five seeds. Ten faults per kind per pair-day, at least 100 rows apart.
- No file names a private project, employer, client or path outside the repository.
- Tests: `python -m pytest tests -q -p no:cacheprovider` from the repository root. Real files are read from the folder in the environment variable `TICKAUDIT_DATA`.
- Agents here cannot run Git. G runs `git init` before Task 1 and commits at each **Checkpoint**; the agent supplies the file list and message.

## Review Focus

1. **A pair-day with only a trades file** (the usual case for bought data): cross-file rules say `missing` and the audit finishes. Task 4.
2. **A truncated zip or an empty file:** that pair-day is reported as unreadable, the others are still audited, exit status 1. Task 4.
3. **A file with a header line,** as Binance's futures files have: a message naming the file and the cause, not a stack trace. Task 1.
4. **`--learn` on a single day:** the rules still run and are written; the learned part is refused with the reason. Task 7.
5. **A very short or flat day** (fewer than 17 trades, or one constant price): no crash, no division by zero, no leads. Task 6.

## Files

| Path | Holds |
| --- | --- |
| `src/tickaudit/units.py`, `days.py` | exact numbers; reading pair-days |
| `src/tickaudit/result.py`, `rules.py`, `crossfile.py` | the result type; seven single-file rules; four cross-file rules |
| `src/tickaudit/audit.py`, `report.py`, `cli.py`, `fetch.py` | running an audit; writing it; commands; download |
| `src/tickaudit/faults.py` | the 18 fault kinds, planting, truth |
| `src/tickaudit/windows.py`, `detector.py`, `daycheck.py` | features and generic edits; the detector and baselines; the day check |
| `src/tickaudit/benchmark.py` | scoring and the table |
| `src/tickaudit/server.py` | tools for AI agents |
| `tests/conftest.py` | `make_day`, which writes tiny made-up days |

---

### Task 1: Exact reader

**Files:** Create `pyproject.toml`, `LICENSE` (MIT), `.gitignore` (`data/`, `reports/`, `*.zip`, `*.CHECKSUM`, caches), `AGENTS.md` (runtime, tests, data location, layout) with a `CLAUDE.md` importing it, `src/tickaudit/{__init__,units,days}.py`, `tests/conftest.py`, `tests/test_days.py`.

**Interfaces — Produces:**
- `units.SCALE = 10**8`; `units.to_units(values: pd.Series) -> np.ndarray` (int64, from numbers or strings). Values of 2e7 or more, and all candle fields, go through `Decimal`, because rounding a float is only exact below that.
- `days.PairDay`: dataclass with `pair: str`, `day: str`, `trades: DataFrame`, `aggs: DataFrame | None`, `candles: DataFrame | None`.
  - `trades`: `id, price, qty, quote, time, us, maker`
  - `aggs`: `agg_id, price, qty, first_id, last_id, time, us, maker`
  - `candles`: `minute, open, high, low, close, volume, quote_volume, count, taker_volume, taker_quote`
  - `time` is as published; `us` is microseconds; `minute` is minutes since the epoch.
- `days.find_days(root: Path) -> list[tuple[str, str]]`, sorted, from the trades files present.
- `days.read_day(root: Path, pair: str, day: str) -> PairDay`, reading `.zip` or `.csv`; raises `days.UnreadableFile(path, reason)`.
- `conftest.make_day(root, pair="AAAUSDT", day="2026-07-01", n=600, seed=0, unit="us", views=("trades","aggTrades","klines")) -> Path`: consistent trades on a 0.01 price step and 0.001 quantity step, with the other views built from them.

- [ ] **Step 1: Write the failing tests**
  - `test_units_are_exact`: `to_units(pd.Series(["80395327.98313000", "0.00000001"])).tolist() == [8039532798313000, 1]`
  - `test_float_and_string_agree`: both routes give equal arrays for 10,000 random two-decimal prices below 2e7
  - `test_reads_all_views`: a `make_day` pair-day has 600 trades, `trades.id` rises by 1, and `candles["count"].sum() == 600`
  - `test_millisecond_and_microsecond_days_match`: `unit="ms"` and `unit="us"` days with whole-millisecond times give equal `us`
  - `test_absent_views_are_none`: with `views=("trades",)`, `aggs is None and candles is None`
  - `test_zip_and_csv_agree`: the same frames from either
  - `test_header_is_explained`: a trades file starting `id,price,qty,...` raises `UnreadableFile` whose text holds the file name and `header`
  - `test_empty_and_truncated`: a 0-byte file and a zip cut in half each raise `UnreadableFile`
- [ ] **Step 2: Run** `pytest tests/test_days.py -q`. Expected: import errors.
- [ ] **Step 3: Implement** the four modules. The unit is milliseconds when the median time is below 1e14, otherwise microseconds; odd rows are left for the `time_in_day` rule.
- [ ] **Step 4: Run** the tests. Expected: 8 passed.
- [ ] **Step 5: Confirm on real files:** a throwaway loop over `find_days(TICKAUDIT_DATA)` reads 30 pair-days; ETHUSDT 2025-10-10 has 12,594,514 trades and reads in under 30 seconds.

### Task 2: Single-file rules

**Files:** Create `src/tickaudit/{result,rules}.py`, `tests/test_rules.py`.

**Interfaces — Consumes:** `PairDay`. **Produces:**
- `result.RuleResult`: dataclass `rule: str`, `status: str`, `spans: DataFrame` (`first_row, last_row, detail`; rows are positions in `trades`), `note: str`.
- `rules.SINGLE: dict[str, Callable[[PairDay], RuleResult]]` with keys `trade_ids, time_order, time_in_day, positive, quote_amount, grid, silence`.
- `rules.infer_step(values: np.ndarray) -> int | None`: the largest power of ten, in units, that divides at least 99.9% of values.
- `rules.flagged_rows(results: Iterable[RuleResult], n: int) -> np.ndarray` (bool, from `fail` spans only).

- [ ] **Step 1: Write the failing tests**
  - `test_clean_day_passes`: every rule returns `pass`
  - `test_each_rule_fails_on_its_fault`, one case per rule, asserting status `fail` and the span at the damaged row: row 100 deleted; rows 100 and 101 swapped in time; row 100's time in milliseconds among microseconds; quantity 0; quote amount plus one unit; price plus 0.001
  - `test_silence_is_listed`: a 301-second gap gives `listed`, a 299-second gap gives `pass`
  - `test_grid_missing_when_unknown`: prices with random eighth decimals give `missing` with a note
  - `test_deletion_span_touches_both_sides`: the span covers the rows either side of the hole
  - `test_large_quote_amount`: price 122,574.46 times quantity 36.55600000 passes `quote_amount`
- [ ] **Step 2: Run.** Expected: failures on import.
- [ ] **Step 3: Implement.** For `quote_amount`, divide price and quantity by their inferred steps before multiplying, so the product fits `int64`; compare exactly. Where a step is unknown, use `Decimal` on up to 1,000,000 rows and otherwise return `missing`.
- [ ] **Step 4: Run.** Expected: all pass.

### Task 3: Cross-file rules

**Files:** Create `src/tickaudit/crossfile.py`, `tests/test_crossfile.py`.

**Interfaces — Consumes:** `PairDay`, `RuleResult`. **Produces:** `crossfile.CROSS: dict[str, Callable[[PairDay], RuleResult]]` with keys `agg_ids, agg_values, candle_values, candle_minutes`. Spans are the rows of `trades` belonging to the aggregated trade or minute; `detail` names the field, the published value and the rebuilt one.

- [ ] **Step 1: Write the failing tests**
  - `test_clean_day_passes`
  - `test_absent_view_is_missing`: without `aggs`, both `agg_*` rules are `missing`; likewise candles
  - `test_one_unit_is_enough`: one trade's price raised by one step fails `agg_values` with a span covering that row
  - `test_deleted_trade`: fails `agg_ids`, `agg_values` or both, and `candle_values`
  - `test_side_flip`: fails `agg_values` and `candle_values` on `taker_volume`
  - `test_halt_is_listed`: 80 minutes with no trades and no candles, and an empty candle, give `listed`
  - `test_missing_candle_with_trades_fails`: `candle_minutes` is `fail`
- [ ] **Step 2: Run.** Expected: failures on import.
- [ ] **Step 3: Implement.** Match trades to aggregated trades by `searchsorted` on `first_id`; group sums on integers.
- [ ] **Step 4: Run.** Expected: all pass.
- [ ] **Step 5: Confirm on real files:** all 30 pair-days give no `fail`; only 2023-03-24 lists `silence` and `candle_minutes`, with 80 absent and 72 empty candles. **Any other result stops the task:** find the cause before changing a rule.

### Task 4: The audit command

**Files:** Create `src/tickaudit/{audit,report,fetch,cli}.py`, `tests/test_audit.py`, `tests/test_fetch.py`.

**Interfaces — Consumes:** `SINGLE`, `CROSS`, `find_days`, `read_day`. **Produces:**
- `audit.DayAudit`: dataclass `pair, day, rows: int, results: list[RuleResult], error: str | None`.
- `audit.audit_folder(root: Path, pairs=None, days=None) -> list[DayAudit]`, one process per pair-day up to four at a time.
- `report.write(audits, out: Path, leads=None, day_scores=None) -> None`, writing the files in design section 8.
- `fetch.fetch_all(root, base=BASE) -> list[str]` returning paths that failed.
- `cli.main(argv=None) -> int`; console script `tickaudit`.

- [ ] **Step 1: Write the failing tests**
  - `test_ledger_adds_up`: `rows_read == rows_flagged + rows_clean` for every line, and a row that breaks two rules is counted once in `rows_flagged`
  - `test_trades_only_folder`: exit 0; `rules.csv` shows the four cross-file rules as `missing`
  - `test_bad_file_does_not_stop_the_rest`: one truncated zip among three days gives exit 1, two days audited, and the bad file named in `summary.md`
  - `test_exit_status`: rule failures alone still exit 0, because the audit itself worked
  - `test_output_never_lands_in_data`: `--out` inside the data folder is refused
  - `test_fetch_resumes_and_rejects_damage`: against a `file://` tree, a second run fetches nothing, a damaged local file is fetched again, and a damaged source file is reported and not saved
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** `fetch` writes to a `.part` name, checks the SHA-256, then renames.
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Step 5: Time it:** `tickaudit audit "$TICKAUDIT_DATA" --out reports/clean` on all 30 pair-days, expected under 3 minutes.
- [ ] **Checkpoint:** "Audit Binance trade files with eleven exact rules".

### Task 5: Planted faults

**Files:** Create `src/tickaudit/faults.py`, `tests/test_faults.py`.

**Interfaces — Consumes:** `read_day`. **Produces:**
- `faults.KINDS: dict[str, Kind]`; `Kind` has `name`, `length: int`, `reproduced_by: frozenset[tuple[str, str]]`.
- `faults.plant(root: Path, out: Path, pairs, days, per_kind=10, spacing=100, seed=0) -> DataFrame`, writing faulted trades files, linking the untouched views, and returning and saving `truth.csv` (`fault_id, kind, pair, day, first_row, last_row`). Rows are positions in the faulted file; for a deletion, the two rows beside the hole.

| Kind | What is done | Reproduced by |
| --- | --- | --- |
| `price_offset` | plus or minus 3 to 20 steps | (offset, price), (copy, price) |
| `price_nudge` | plus or minus 1 step | (offset, price), (copy, price) |
| `price_scale` | times 10 or 0.1 | (scale, price) |
| `price_coarse` | 20 rows rounded to 10 steps | (offset, price), (copy, price) |
| `price_special` | 0, 99999.99 or 0.01 | (zero, price), (scale, price) |
| `qty_scale` | times 10, 100 or 1000 | (scale, qty) |
| `qty_zero` | 0 | (zero, qty) |
| `side_flip` | side reversed | (flip, side) |
| `price_qty_swap` | the two exchanged | (swap, price_qty) |
| `quote_wrong` | quote amount times 1.01; nothing else changed | none |
| `stale_price` | 20 rows hold the first one's price | (copy, price), (offset, price) |
| `interpolated` | 20 rows on a straight line between their ends, rounded to the step | (offset, price), (copy, price) |
| `foreign_rows` | 20 rows' price and quantity from another pair | (scale, price), (scale, qty) |
| `time_shift` | 50 rows moved 2 seconds later | (shift, time) |
| `time_copied` | 50 rows carry the first one's time | (copy, time) |
| `replay` | 20 rows' price, quantity and side repeat those 200 rows earlier | (copy, price), (copy, qty), (offset, price) |
| `deleted` | 20 rows removed | none |
| `duplicated` | one row repeated | none |

- [ ] **Step 1: Write the failing tests**
  - `test_all_kinds_planted`: counts are 10 for each of 18 kinds; no two faults are within 100 rows
  - `test_truth_points_at_the_damage`: for every fault, the rows named differ from the original (or, for a deletion, the ids jump between them), and every row outside all spans equals its original
  - `test_no_empty_faults`: a planted fault always changes something; a place where it would not (a 20-row block that is already one price) is redrawn
  - `test_quote_amount_recomputed`: only `quote_wrong` fails the `quote_amount` rule, on a day with quantities small enough to stay on the step
  - `test_same_seed_same_files`
  - `test_original_untouched`: hashes of the source folder are unchanged
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** Pick positions first on the clean file, apply value faults, then deletions and duplicates from the end backwards, and compute output rows last. Times that break order are left broken.
- [ ] **Step 4: Run.** Expected: all pass.

### Task 6: Features, generic edits and the detector

**Files:** Create `src/tickaudit/{windows,detector}.py`, `tests/test_detector.py`.

**Interfaces — Consumes:** `PairDay`, `rules.flagged_rows`, `rules.infer_step`, `Kind.reproduced_by`. **Produces:**
- `windows.WIDTH = 17`; `windows.take(trades, rows) -> np.ndarray` of shape `(n, 17, 4)` for price, quantity, side, time in `us`; edges repeat the end row.
- `windows.features(win: np.ndarray, price_step: int) -> tuple[np.ndarray, list[str]]` (float32). Training and scoring both use it.
- `windows.EDITS: frozenset[tuple[str, str]]` = `{(offset, price), (scale, price), (copy, price), (zero, price), (scale, qty), (copy, qty), (zero, qty), (flip, side), (shift, time), (copy, time), (swap, price_qty)}`; `windows.edit(win, price_step, rng, allowed=EDITS) -> tuple[np.ndarray, list]`, changing the centre row only and returning the pairs used.
- `detector.fit(days: list[PairDay], seed: int, allowed=EDITS, max_rows=200_000)`, returning a fitted model.
- `detector.score_folds(days, seeds=range(5), allowed=EDITS, rows=None) -> dict[tuple[str, str], np.ndarray]`: rank-averaged scores in [0, 1] for each pair-day; folds are calendar days.
- `detector.leads(scores, eligible, budget=1e-4) -> np.ndarray` of row positions, highest first.
- `detector.robust_z(day) -> np.ndarray`; `detector.isolation(days, seed) -> dict`, scoring like `score_folds`.

- [ ] **Step 1: Write the failing tests**
  - `test_features_have_no_scale`: multiplying every price and the step by 10, or adding a day to every time, leaves features equal
  - `test_feature_names_hide_nothing`: no name contains a rule name, `pair`, `day` or `date`
  - `test_edit_changes_only_the_centre` and `test_edit_respects_allowed`: 2,000 edits with a pair removed never use it
  - `test_no_day_scores_itself`: with `fit` replaced by a recorder, no fold's training days include the scored day
  - `test_flagged_rows_never_train`
  - `test_budget`: 100,000 distinct scores give 10 leads
  - `test_finds_an_obvious_edit`: on made-up days with prices moved 500 steps, at least 90% are above the budget's threshold
  - `test_short_and_flat_days`: days of 5 trades and of one constant price score without warnings and give no leads; `leads` returns nothing when all scores tie
  - `test_same_seed_same_scores`
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** LightGBM with 200 trees, 63 leaves, learning rate 0.05, `deterministic=True`. Half the training rows get one to three edits. Score in chunks of 500,000 rows. Price steps come from the pair's own training days.
- [ ] **Step 4: Run.** Expected: all pass, in under a minute.

### Task 7: The day check, and `--learn`

**Files:** Create `src/tickaudit/daycheck.py`, `tests/test_daycheck.py`; modify `audit.py`, `report.py`, `cli.py`, `tests/test_audit.py`.

**Interfaces — Consumes:** everything above. **Produces:**
- `daycheck.minutes(day: PairDay) -> DataFrame`: per-minute trade count, median and spread of log quantity, share of buyer-initiated volume, price range in steps, share of repeated times, share of whole-number quantities.
- `daycheck.day_scores(days: list[PairDay]) -> DataFrame` (`pair, day, auc, top_features`), cross-validated in half-hour blocks so neighbouring minutes never fall on both sides.
- `audit.learn(root, audits) -> tuple[DataFrame, DataFrame]`: leads (`pair, day, row, id, score, reasons`) and day scores. `reasons` are the three features with the largest LightGBM contributions.

- [ ] **Step 1: Write the failing tests**
  - `test_changed_feed_stands_out`: among four alike made-up days, one with quantities times 1,000 has AUC above 0.95 while the others stay below 0.75
  - `test_learn_needs_two_days`: with one day, `ledger.csv` and `rules.csv` exist, `leads.csv` does not, exit 2, and the message says two days are needed
  - `test_leads_are_not_flags`: no row is in both `leads.csv` and `flags.csv`
  - `test_wording`: `summary.md` calls them leads, and never puts "error" in the same sentence
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** Fewer than two half-hour blocks for a day gives an empty score, not a number.
- [ ] **Step 4: Run the whole suite.** Expected: all pass.
- [ ] **Checkpoint:** "Add the learned detector and the day check".

### Task 8: The benchmark

**Files:** Create `src/tickaudit/benchmark.py`, `tests/test_benchmark.py`; modify `cli.py`.

**Interfaces — Consumes:** `faults.plant`, `audit.audit_folder`, `audit.learn`'s scoring path, `KINDS`. **Produces:**
- `benchmark.caught(truth, rows_by_day, slack=1) -> Series[bool]`: a fault is caught when a flagged or lead row falls within its span, widened by `slack` rows each side.
- `benchmark.false_alarms(truth, rows_by_day, n_rows, slack=8) -> float`: flagged rows further than `slack` from any fault, per 10,000 rows outside those zones. Cross-file rules flag whole minutes, so theirs is measured by running them on the untouched files.
- `benchmark.run(root, out, seed=0) -> dict`, writing `benchmark.json` and `benchmark.md`.
- Table columns, in order: kind; faults planted; single-file rules; detector; detector, kind unseen; spread across seeds (lowest to highest single-seed rate); single-file rules plus detector; robust z-score; isolation forest; cross-file rules. Two last rows: false alarms and leads per 10,000 rows.
- A second table, the day check: AUC of each clean pair-day, and of the same pair with one day's quantities multiplied by 1,000.

**Changed on 24 December 2026, before any run:** scored methods are read at the level that one in 10,000 untouched rows exceed, not at the alert budget (design, section 7, says why). So the table's last rows are the false alarms per 10,000 untouched rows, and the share of faults that the leads file itself would hold beside the most it could hold.

- [ ] **Step 1: Write the failing tests**
  - `test_caught_by_hand` and `test_false_alarms_by_hand`: a five-fault truth table with answers worked out in the test
  - `test_unseen_removes_the_pairs`: for every kind, the refit for its unseen column receives `EDITS - reproduced_by`; kinds with no pairs reuse the full model and are marked as such
  - `test_same_path_as_audit`: `run` calls `audit_folder` and the `learn` scoring path, checked with spies
  - `test_every_rate_has_its_false_alarm`: each method column in the table has a value in the false-alarm row
  - `test_day_table`: holds every clean pair-day and one changed day per pair
  - `test_same_seed_same_table`: two runs on made-up days give identical files
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** Refit once per distinct set of removed pairs, not per kind, with two seeds. For refits, set the threshold on a fixed random sample of at most 500,000 rule-passing rows per pair-day, and score all planted rows. Each rate carries a 95% Wilson interval.
- [ ] **Step 4: Run.** Expected: all pass.
- [ ] **Step 5: Trial on one pair first** (LTCUSDT, six days), and read the table for anything too good or impossible. Check by eye ten faults that the detector caught and ten it missed.
  **Changed on 24 December 2026, before any run:** the trial uses other dates (LTCUSDT and SOLUSDT on 2023-03-24, 2024-12-31 and 2025-01-01), so that nobody has seen a detector score on the six benchmark days before the one run that counts.
- [ ] **Step 6: Run the full benchmark once, seed 0,** in the background; expected within an hour. The table is published as it comes out. Any later change to features, kinds or settings is written in the build record with the reason, and both tables are kept.
- [ ] **Checkpoint:** "Add the benchmark".

**The scored run, 24 December 2026.** Run once, with seed 0, on the six benchmark days and three pairs: 17.8 million trades, 3,240 planted faults, 40 minutes. Its numbers are in `docs/benchmark/` as they came out. Nothing in the features, edits, fault kinds or settings changed after the trial or after the run. The code was reviewed before the run, and nobody had seen a detector score on those days. While it ran, the sentences under the table were made clearer; `benchmark.md` was then written again by the same command's code from the run's `benchmark.json`, and every line of its tables is the same in both.

### Task 9: The server

**Files:** Create `src/tickaudit/server.py`, `tests/test_server.py`; modify `cli.py`, `pyproject.toml` (extra `agent = ["mcp>=2,<3"]`).

**Interfaces — Consumes:** `find_days`, `audit_folder`, `learn`, `report.write`. **Produces:** `server.build(data: Path, reports: Path) -> MCPServer` (`from mcp.server.mcpserver import MCPServer`) with tools `list_days()`, `run_audit(pairs, days, learn=False) -> report id`, `read_summary(report)`, `read_rules(report)`, `read_rows(report, table: "flags" | "leads", offset=0, limit=50)`.

- [ ] **Step 1: Write the failing tests**, calling tools through `server.call_tool`
  - `test_round_trip`: run an audit on made-up days, then read its summary and flags
  - `test_paths_cannot_escape`: report ids `../x`, `/etc` and a symlink out of the folder are refused with a readable message
  - `test_pages`: `limit` is capped at 200, and the answer gives the total and the next offset
  - `test_data_folder_unchanged`: hashes before and after every tool are equal
  - `test_missing_is_explained`: a pair-day without candles is described as "could not be checked", not as passing
  - `test_annotations`: reading tools carry `read_only_hint=True`; `run_audit` carries `destructive_hint=False`
- [ ] **Step 2: Run.** Expected: failures.
- [ ] **Step 3: Implement.** Without the `mcp` package, `tickaudit serve` prints the install line and exits 2.
- [ ] **Step 4: Run.** Expected: all pass.
- [ ] **Step 5: Try it for real:** give an agent the server and the question "which of these days can I trust, and why?" on a faulted folder. Record what it got wrong or could not find, and fix the tool texts.

### Task 10: Independent check, README and build record

**Files:** Create `README.md`, `DATA-LICENCE.md`, `docs/build-record/{reviews,numbers}.md`, `tests/test_repository.py`.

- [ ] **Step 1: Blind recomputation.** A second agent (Codex, run by G) gets the design, the faulted folder, `truth.csv` and the kit's flag and lead rows, but not `benchmark.py` or the table. It recomputes catch and false-alarm rates for every kind and method. Agreement is to the last printed digit; each difference goes into `numbers.md` with its cause.
- [ ] **Step 2: Write the failing tests**
  - `test_readme_table_is_generated`: the block between the README's markers equals `benchmark.md`
  - `test_nothing_forbidden_is_tracked`: no `.zip`, `.parquet`, model file, or file above 1 MB outside ignored folders
  - `test_no_private_names`: reads extra words from the file named in `TICKAUDIT_PRIVATE_WORDS`, kept outside the repository, and skips with a message if unset
- [ ] **Step 3: Write the README:** what it does in three sentences, the table, how to read it and what it does not show, install, commands, the agent server, findings on the real files (including that they were clean), credit to Binance Vision, link to the build record. If the detector adds little over the rules, say so above the table.
- [ ] **Step 4: Write `reviews.md`** from the reviews that happened, including what they caught, and `numbers.md`.
- [ ] **Step 5: Run the whole suite, then install into a clean environment and run `tickaudit audit`.** G does the install, which needs the network.
- [ ] **Checkpoint:** "Publish the benchmark, README and build record". G reviews the file list and remote before any push.
