# tickaudit: design

23 December 2026. This is the first document of the build record: what the kit does, and why.

## 1. What it is

A tool that checks files of exchange trades for faults, in two layers:

- **Rules.** Things that must hold exactly. Breaking one is a violation.
- **A learned detector.** It ranks rows that pass the rules but look unnatural. What it returns are leads to check, never proven errors.

It comes with a benchmark on real trading days with faults planted in them, and a read-only server that lets an AI agent run an audit and read the results. The method is the point. Binance spot files are used because they are public, may be used for non-commercial open work, and publish the same trades three ways.

## 2. What the data allows

Binance publishes every spot trade, the same trades grouped by order and price ("aggregated trades"), and one-minute candles. Each can be rebuilt from the first.

Measured before any rule was written, on 30 pair-days (ETHUSDT, SOLUSDT and LTCUSDT; 24 March 2023, 31 December 2024, 1 January 2025, 10 October 2025, and the first of each month from July to December 2026):

| Check | Result |
| --- | --- |
| Trade ids rise by exactly one | all 30 |
| Times never go backwards | all 30 |
| Aggregated trades cover the trade ids with no gap or overlap, and match on price, quantity, side and time | all 30 |
| Candles match trades in all nine fields | all 30 |
| Aggregated trades whose trades carry different times | none |

Consequences:

- **No tolerance is needed.** Cross-file rules are exact. An apparent mismatch in two candle quote volumes on 10 October 2025 came from floating-point rounding in the measuring script and vanished with exact decimals. The kit therefore holds prices and amounts as integers in units of 1e-8.
- **The 2023 halt is visible and legitimate:** 1,360 candles instead of 1,440, 72 of them empty, and about 2 hours 33 minutes without a trade. Silence that all views agree on is listed, not failed.
- **Units change:** times are in milliseconds up to 31 December 2024 and microseconds from 1 January 2025.
- **With all three views, exact rules should catch almost any damage to one of them.** A learned detector earns its place where a second view does not exist, which is the usual case for bought data. The benchmark therefore scores two situations: the trades file alone, and all three views.

## 3. Scope

Version 0.1 (this plan): Binance trades, aggregated trades and candles; rules, detector, benchmark, server, build record.

Version 0.2 (a separate plan): quote files, from Tardis and from Databento, with book checks. Results on licensed Databento files stay private.

Later: US equities from IEX's historical files, once IEX confirms in writing that results and extracts may be published.

Not in scope: trading signals or any market result; deep learning; rebuilding an order book.

**It fails, even if it runs, if:**

- a lead is presented as a proven error;
- a catch rate is shown without its false-alarm rate;
- catch rates on planted faults are presented as recall of unknown errors in real files;
- a missing input is reported as a pass or a fail;
- a raw data file, an extract of one, or a trained model is committed.

## 4. Input

A folder in Binance's own layout: `spot/daily/{trades,aggTrades}/PAIR/PAIR-{trades,aggTrades}-DAY.zip` and `spot/daily/klines/PAIR/1m/PAIR-1m-DAY.zip`, or the same names with `.csv`. Files have no header. `trades` is required for a pair-day; the other two may be absent. A `fetch` command downloads the benchmark days and checks each against the SHA-256 that Binance publishes.

## 5. Rules

Every rule returns one status per pair-day: **pass**, **fail**, **listed** (true and worth knowing, not a fault), or **missing** (an input it needs is absent, or could not be determined). Failures and listings name the rows.

| Rule | Input | Holds when |
| --- | --- | --- |
| `trade_ids` | trades | ids rise by exactly one |
| `time_order` | trades | times never go backwards |
| `time_in_day` | trades | every time falls inside the file's UTC day, all in one unit |
| `positive` | trades | price, quantity and quote amount are above zero |
| `quote_amount` | trades | quote amount equals price times quantity |
| `grid` | trades | prices sit on the price step and quantities on the quantity step, each inferred from the file; missing if no step fits 99.9% of rows |
| `silence` | trades | no stretch above five minutes without a trade, counting from midnight to the first trade and from the last trade to midnight; gaps are listed, never failed |
| `agg_ids` | trades, aggTrades | aggregated trades cover the trade ids exactly once |
| `agg_values` | trades, aggTrades | each aggregated trade matches its trades on price, summed quantity, side and time |
| `candle_values` | trades, klines | each candle matches its minute's trades in all nine fields |
| `candle_minutes` | trades, klines | every minute with trades has a candle; minutes with neither are listed |

The first seven are the **single-file rules**; the last four are the **cross-file rules**.

A ledger accounts for every row read, once: rows read, rows flagged by each rule, rows clean.

## 6. The detector

- **Unit:** one trade, seen in a window of 17 trades (itself and eight either side) from the trades file alone.
- **Features carry no scale:** prices in price steps from the window's median, quantities as logs relative to the window, time gaps as logs, side runs, and side against price direction. No absolute price, no pair name, no date, and no rule results: training rows are chosen because they pass the rules, so a rule flag would give the label away.
- **Training labels come from generic random edits,** not from the benchmark's fault kinds. Rows that pass the single-file rules are presumed clean; a sample gets one to three random edits and is labelled 1. An edit is an (operation, field) pair: offset, scale, copy a neighbour, zero, flip, swap or shift, on price, quantity, side or time.
- **Out of fold by day:** no day is scored by a model that saw it.
- **Threshold as an alert budget:** one lead per 10,000 rule-passing rows of the day being scored. That fixes how many leads a person gets; it is not a false-alarm rate, which can only be measured where the truth is known. The benchmark knows the truth and uses such a rate (section 7).
- **Five seeds,** each seed's scores turned into ranks within the day, then averaged.
- **Baselines on the same terms:** a robust z-score of price changes, and an isolation forest on the same features.
- **Day check:** for each pair, a classifier tries to tell one day's per-minute summaries from the other days'. A high score means the day differs, with the features that separate it. Markets differ between days too, so the clean days' own scores are always shown beside a day whose feed was changed on purpose.

## 7. The benchmark

- **Days:** the first of each month from July to December 2026, three pairs, 18 pair-days. The other four dates serve to test the rules on known events.
- **Planting:** ten faults of each kind in each pair-day, in the trades file only, at least 100 rows apart, with the truth recorded. Where a fault changes a price or quantity, the quote amount is recomputed, so that the arithmetic rule cannot give it away; one kind leaves it wrong on purpose.
- **Kinds:** price offset; price moved one step; price scaled; price rounded coarser; special-value price; quantity scaled; zero quantity; side flipped; price and quantity swapped; wrong quote amount; block of stale prices; block of interpolated prices; block of rows from another pair; block shifted in time; block with one copied time; block replayed from earlier; deleted rows; duplicated row.
- **Never seen, for real:** some generic edits can reproduce a named kind. Each kind lists the pairs that can. To score a kind as unseen, the detector is retrained with those pairs removed. Both numbers are shown.
- **Same path:** the benchmark runs the code a user runs, on a folder where faults are present on every day and nothing tells the detector which days or rows are clean.
- **What counts as caught:** every scored method (the detector, the detector with a kind's edits removed, and each baseline) is read at the same point. A planted fault is caught when one of its rows, or a row right beside it, scores above the level that one in 10,000 of the same day's untouched rows exceed. Untouched rows are those more than eight rows from any planted fault; the truth is used to set this level and for nothing else. A rule catches a fault when it flags one of the fault's rows or a row right beside it.
- **Why not the alert budget** (changed on 24 December 2026, before any benchmark run): the budget gives a day of 67,000 trades six leads, against 180 planted faults, so the faults would compete with each other for leads. No method, however good, could have caught more than 42% on average, and 7% on the thinnest pair. Damage in a real file is rare and does not compete in this way. The share of planted faults that the leads file itself would hold is still shown, with the most it could hold.
- **The table:** one row per kind, with catch rates for single-file rules, detector, detector with the kind's edits removed, single-file rules plus detector, each baseline, and cross-file rules; the spread across seeds; and under it the false alarms per 10,000 untouched rows, as measured, for each. A command writes it, and the README embeds it. Nothing is typed by hand.
- **Read it as:** how well the kit catches its own planted faults on these days. It is not recall of unknown errors in other files.
- **If the detector adds little, the README says so.**

## 8. Commands and outputs

- `tickaudit fetch [--root DIR]` downloads the benchmark days.
- `tickaudit audit DIR [--learn] [--out DIR]` writes `ledger.csv`, `rules.csv` (every rule's status, including missing), `flags.csv`, and `summary.md`; with `--learn`, also `leads.csv` and `days.csv`. The learned part needs at least two days.
- `tickaudit score DIR [--out DIR] [--seed N]` builds the benchmark and writes `benchmark.md` and `benchmark.json`.
- `tickaudit serve --data DIR --reports DIR` starts the server for AI agents.

## 9. The server

Tools: list the pair-days available, run an audit, read a report's summary, read its rule statuses, read its flags or leads a page at a time. It never changes a data file, writes only inside the reports folder, and refuses any path outside the two folders it was started with. Answers are small and say how much was left out.

## 10. The build record

`docs/build-record/` holds this design, the plan, one entry per review with what it caught, and how each published number was checked. The benchmark's main numbers are recomputed by a second agent working from this document and the planted truth, without seeing the kit's scoring code; disagreements are recorded with their cause.

## 11. Licences and limits

- Code: MIT.
- Tables and charts derived from Binance data: CC BY-NC-SA 4.0, credited to Binance Vision, with no implied endorsement.
- Raw files, extracts and trained models are never committed. Unit tests use tiny made-up files.
- Python 3.11 or later. A full benchmark should finish within an hour on a laptop with 18 GB of memory.
