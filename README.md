# tickaudit

[![tests](https://github.com/gwbertucci/tickaudit/actions/workflows/tests.yml/badge.svg)](https://github.com/gwbertucci/tickaudit/actions/workflows/tests.yml)

Bad market data can spoil a backtest without anyone noticing. tickaudit checks files of exchange trades for damage: rows that are missing, repeated or out of order, and prices, sizes, sides or times that are wrong. Eleven exact rules say what is broken, and a learned detector adds leads: rows that break no rule but look unlike the trades around them. It reads Binance's public spot files, comes with a benchmark of 3,240 faults planted in real trading days, and can serve its reports to AI agents.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/faults-caught-dark.svg">
  <img alt="From the trades file alone, rules and detector together catch 66% of planted faults. Exact rules alone catch 39%, the detector alone 48%, a robust z-score 32% and an isolation forest 4%. With two more files from the exchange, exact rules catch 100%." src="docs/images/faults-caught-light.svg">
</picture>

## What it finds

Faults of 18 kinds, 10 of each per file, were planted in copies of real trades files: three crypto pairs (ETHUSDT, SOLUSDT, LTCUSDT) on six days of 2026.

| Method | Planted faults caught | False alarms per 10,000 rows |
| --- | ---: | ---: |
| Single-file rules: seven exact checks that need only the trades file | 39% | 0.00 |
| Detector: a model trained on random damage | 48% | 0.99 |
| Single-file rules and detector together | 66% | 0.99 |
| Cross-file rules: four exact checks of the trades file against two other files | 100% | 0.00 on undamaged files, 1,838 in the damaged copies |
| Robust z-score, for comparison: how unusual a price change is for the day | 32% | 0.85 |
| Isolation forest, for comparison: a standard method for finding outliers | 4% | 0.99 |

- The shares are for this mix, every kind in equal numbers. Another mix gives other totals.
- The cross-file rules compare the trades with the exchange's own aggregated trades (the same trades, grouped by order and price) and one-minute candles (price and volume summaries). They catch everything here because only the trades file was damaged. Data from other sources may come without those two files, and the other methods are for that case.
- One of the cross-file rules compares whole minutes and names every trade of a minute whose candle does not fit: in the damaged copies 1,838 of every 10,000 undamaged rows, where the single-file rules name none. It tells which minute is wrong, not which trade.
- The detector and the two comparison methods score every row. Each is read at the level that at most one in 10,000 undamaged rows exceeds, so that the shares caught can be compared.
- That level can only be set where the damage is known, as here. A user gets a short list of leads instead, about one per 10,000 rows. In the benchmark the list held 17% of the faults, and 1,188 of its 1,766 leads (67%) were more than eight rows from any. So many faults in one file compete for the places on the list (at most 42% could have had one); rare damage would not.

### Where the detector helps, and where it does not

Percent caught, for the ten kinds of which the single-file rules catch less than a third (a price step, or tick, is the smallest move a price can make):

| Kind of fault | Single-file rules | Detector | Detector, trained without edits like it | Robust z-score |
| --- | ---: | ---: | ---: | ---: |
| one price moved 3 to 20 price steps | 0 | 99 | 4 | 64 |
| buyer and seller sides exchanged on one trade | 0 | 88 | 8 | 0 |
| one price moved one price step | 0 | 82 | 1 | 1 |
| 50 trades given one time | 0 | 35 | 32 | 0 |
| 20 trades repeating those 200 rows earlier | 0 | 21 | 12 | 56 |
| 20 prices and quantities taken from another pair | 32 | 16 | 23 | 100 |
| 20 prices replaced by a straight line | 0 | 12 | 9 | 0 |
| 20 prices rounded ten times coarser | 0 | 11 | 3 | 43 |
| one quantity 10, 100 or 1,000 times too large | 0 | 7 | 4 | 0 |
| 20 trades held at one price | 0 | 6 | 7 | 3 |

- The detector learns from random edits made to real rows, and adds most where such an edit resembles the fault: 99, 88 and 82% in the first three rows, against 0 for the single-file rules. Trained without those edits, it finds 4, 8 and 1%. So it mostly finds the kinds of damage it was taught. That column averages two training runs, not five, and can come out higher.
- It is weak on blocks of damaged rows, which hide each other, and on wrong sizes. The plain z-score beats it on rows from another pair, on copied blocks of trades and on coarse prices.
- Where a rule already catches a fault, it adds nothing. Of the other eight kinds, the rules alone catch every zero quantity, wrong quote amount (price times quantity), removed block and doubled row, and 93% of the shifted times.
- On the remaining three kinds (a price ten times off, a price such as zero, price and quantity exchanged) it reaches 100%, but so does the z-score alone.

<details>
<summary>The full benchmark: every kind with its 95% interval, how each number was made, and the check of whole days</summary>

<!-- benchmark:start -->

## Benchmark: planted faults

Faults of 18 kinds were planted in copies of the real trades of ETHUSDT, LTCUSDT, SOLUSDT on 6 days (2026-07-01, 2026-08-01, 2026-09-01, 2026-10-01, 2026-11-01, 2026-12-01), 10 of each kind per pair and day, at random places (seed 0). Each cell is the percentage of the planted faults that a method caught, with its 95% interval, as if the faults were independent. These numbers are for planted faults on these days, not for unknown errors in other files.

| Fault | Planted | Single-file rules | Detector | Detector, two seeds | Detector, kind unseen | Lowest to highest single seed | Single-file rules plus detector | Robust z-score | Isolation forest | Cross-file rules |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one price moved 3 to 20 price steps (`price_offset`) | 180 | 0 (0-2) | 99 (96-100) | 99 (97-100) | 4 (2-8) | 97 to 98 | 99 (96-100) | 64 (57-71) | 4 (2-8) | 100 (98-100) |
| one price moved one price step (`price_nudge`) | 180 | 0 (0-2) | 82 (76-87) | 82 (75-87) | 1 (0-4) | 72 to 79 | 82 (76-87) | 1 (0-4) | 0 (0-2) | 100 (98-100) |
| one price ten times too high or too low (`price_scale`) | 180 | 43 (36-51) | 100 (98-100) | 100 (98-100) | 67 (60-74) | 100 to 100 | 100 (98-100) | 100 (98-100) | 7 (4-11) | 100 (98-100) |
| 20 prices rounded ten times coarser (`price_coarse`) | 180 | 0 (0-2) | 11 (7-17) | 12 (8-18) | 3 (1-6) | 10 to 13 | 11 (7-17) | 43 (36-51) | 4 (2-9) | 100 (98-100) |
| one price set to 0, 99999.99 or 0.01 (`price_special`) | 180 | 34 (28-42) | 100 (98-100) | 100 (98-100) | 86 (80-90) | 100 to 100 | 100 (98-100) | 100 (98-100) | 4 (2-8) | 100 (98-100) |
| one quantity 10, 100 or 1,000 times too large (`qty_scale`) | 180 | 0 (0-2) | 7 (4-11) | 8 (5-13) | 4 (2-9) | 7 to 8 | 7 (4-11) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| one quantity set to zero (`qty_zero`) | 180 | 100 (98-100) | 100 (98-100) | 100 (98-100) | 92 (87-95) | 100 to 100 | 100 (98-100) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| buyer and seller sides exchanged on one trade (`side_flip`) | 180 | 0 (0-2) | 88 (83-92) | 89 (84-93) | 8 (5-13) | 86 to 87 | 88 (83-92) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| price and quantity exchanged on one trade (`price_qty_swap`) | 180 | 91 (86-94) | 100 (98-100) | 100 (98-100) | 100 (98-100) | 99 to 100 | 100 (98-100) | 100 (98-100) | 7 (4-12) | 100 (98-100) |
| one quote amount 1% too high (`quote_wrong`) | 180 | 100 (98-100) | 0 (0-2) | 0 (0-2) | 0 (0-2) † | 0 to 0 | 100 (98-100) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| 20 trades held at one price (`stale_price`) | 180 | 0 (0-2) | 6 (3-10) | 8 (5-13) | 7 (4-11) | 5 to 7 | 6 (3-10) | 3 (2-7) | 1 (0-3) | 100 (98-100) |
| 20 prices replaced by a straight line (`interpolated`) | 180 | 0 (0-2) | 12 (8-18) | 11 (7-17) | 9 (6-15) | 7 to 11 | 12 (8-18) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| 20 prices and quantities taken from another pair (`foreign_rows`) | 180 | 32 (26-39) | 16 (11-22) | 18 (13-25) | 23 (17-29) | 12 to 20 | 43 (36-51) | 100 (98-100) | 35 (28-42) | 100 (98-100) |
| 50 times moved two seconds later (`time_shift`) | 180 | 93 (88-96) | 93 (88-96) | 93 (88-96) | 93 (89-96) | 93 to 93 | 93 (88-96) | 0 (0-2) | 1 (0-3) | 100 (98-100) |
| 50 trades given one time (`time_copied`) | 180 | 0 (0-2) | 35 (28-42) | 34 (28-42) | 32 (25-39) | 31 to 39 | 35 (28-42) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| 20 trades repeating those 200 rows earlier (`replay`) | 180 | 0 (0-2) | 21 (15-27) | 21 (16-28) | 12 (8-17) | 17 to 22 | 21 (15-27) | 56 (48-63) | 6 (3-11) | 100 (98-100) |
| 20 trades removed (`deleted`) | 180 | 100 (98-100) | 1 (0-4) | 1 (0-3) | 1 (0-3) † | 0 to 1 | 100 (98-100) | 3 (2-7) | 0 (0-2) | 100 (98-100) |
| one trade written twice (`duplicated`) | 180 | 100 (98-100) | 0 (0-2) | 0 (0-2) | 0 (0-2) † | 0 to 0 | 100 (98-100) | 0 (0-2) | 0 (0-2) | 100 (98-100) |
| False alarms per 10,000 untouched rows |  | 0.00 | 0.99 | 0.99 | 0.99 to 1.00 | 0.99 to 0.99 | 0.99 | 0.85 | 0.99 | 0.00 |

How to read it:

- The detector is a model that learns what a damaged trade looks like from random edits to real rows. What it picks out is a lead: a row to check, not a proven error. The robust z-score (how unusual a price change is for the day) and the isolation forest (a standard method for finding outliers) are simple methods put there for comparison. A price changed on one row gives the z-score two rows with the same score: the change into the row and the change out of it.
- The rules are exact checks, for example that trade ids rise by one. Single-file rules need only the trades file. Cross-file rules compare it with the exchange's own aggregated trades and candles. The faults were planted in the trades file only, so those two files still hold the truth; bought data often comes without them.
- The detector, the z-score and the forest give each row a score. Each is read at the same point: the level that at most one in 10,000 untouched rows of the same pair and day exceed. Untouched rows are more than 8 rows from every planted fault and pass the single-file rules. A fault is caught when one of its rows, or a row right beside it, scores above that level; a rule catches it when it flags such a row. A false alarm is an untouched row above the level, or one that a rule flags. Where many rows share a score, fewer than one in 10,000 lie above the level. The rules' false alarms are counted on the files without faults. In the copies, one of the cross-file rules compares whole minutes and names every trade of a minute whose candle does not fit: it tells which minute is wrong, not which trade.
- The detector averages the scores of its 5 training seeds. "Lowest to highest single seed" gives the rate of the worst and of the best seed on its own; scores are averaged, not rates, so the detector's rate can lie outside that range.
- "Kind unseen" is the detector trained again without the random edits that could reproduce the kind, with 2 seeds; "two seeds" is the full detector on the same terms, for comparison. "Kind unseen" can come out higher than the full detector. Both take their level from the same random sample of at most 500,000 untouched rows per pair and day. † No random edit reproduces this kind, so this cell is the full detector with two seeds. The false alarms under "kind unseen" and "single seed" are the lowest and highest over the models.
- On these days 24 of 180 `interpolated` and 9 of 180 `stale_price` faults change two rows or fewer, so there is little to find in them.
- One rule checks that prices and quantities sit on a fixed step, which it reads from the file. The planted faults changed that step on these days (LTCUSDT 2026-11-01: quantity step 0.001, in the copy 0.0001). Where the copy's step is finer, so many planted rows are off the usual step that the rule takes a finer one as normal; an ordinary file with one such block would not suffer this, so the single-file columns of the `foreign_rows` row may be too low.

The leads file is what a user gets from the detector. Written for the copies, with every row that passes the single-file rules eligible, it has 1,766 leads. They hold 563 of the 3240 planted faults (17%); that many leads could hold at most 1360 (42%). 1188 of the leads (67%) are more than 8 rows from every planted fault and count as false alarms. Over all kinds together the detector column finds 48% of the faults and the leads file holds 17%. They are counted differently: the column judges each fault on its own, while the file has a fixed budget of one lead per 10,000 rows, for which the many planted faults compete.

### Day check

A small classifier tries to tell one day of a pair from its other days: 0.5 means it cannot, 1 that it always can. Days differ by themselves too, so each pair also has one day with its quantities and quote amounts multiplied by 1,000, as a changed feed.

| Pair | Day | File | AUC | What sets it apart |
| --- | --- | --- | --- | --- |
| ETHUSDT | 2026-07-01 | as published | 0.998 | median log size; share of repeated times; spread of log sizes |
| ETHUSDT | 2026-07-01 | quantities times 1,000 | 1.000 | median log size; number of trades; spread of log sizes |
| ETHUSDT | 2026-08-01 | as published | 0.998 | median log size; number of trades; price range, steps |
| ETHUSDT | 2026-09-01 | as published | 0.997 | median log size; spread of log sizes; share of repeated times |
| ETHUSDT | 2026-10-01 | as published | 0.998 | median log size; spread of log sizes; number of trades |
| ETHUSDT | 2026-11-01 | as published | 0.996 | median log size; number of trades; share of repeated times |
| ETHUSDT | 2026-12-01 | as published | 0.998 | median log size; share of repeated times; number of trades |
| LTCUSDT | 2026-07-01 | as published | 0.932 | median log size; share of repeated times; number of trades |
| LTCUSDT | 2026-07-01 | quantities times 1,000 | 1.000 | share of whole-number sizes; median log size; number of trades |
| LTCUSDT | 2026-08-01 | as published | 0.909 | median log size; price range, steps; share of repeated times |
| LTCUSDT | 2026-09-01 | as published | 0.940 | median log size; share of repeated times; price range, steps |
| LTCUSDT | 2026-10-01 | as published | 0.939 | median log size; price range, steps; share of repeated times |
| LTCUSDT | 2026-11-01 | as published | 0.924 | median log size; number of trades; share of repeated times |
| LTCUSDT | 2026-12-01 | as published | 0.883 | median log size; share of repeated times; price range, steps |
| SOLUSDT | 2026-07-01 | as published | 0.991 | median log size; share of repeated times; number of trades |
| SOLUSDT | 2026-07-01 | quantities times 1,000 | 1.000 | share of whole-number sizes; number of trades; share of volume bought by the taker |
| SOLUSDT | 2026-08-01 | as published | 0.953 | price range, steps; median log size; share of repeated times |
| SOLUSDT | 2026-09-01 | as published | 0.987 | median log size; share of repeated times; price range, steps |
| SOLUSDT | 2026-10-01 | as published | 0.957 | median log size; spread of log sizes; share of repeated times |
| SOLUSDT | 2026-11-01 | as published | 0.940 | median log size; number of trades; share of repeated times |
| SOLUSDT | 2026-12-01 | as published | 0.954 | median log size; number of trades; share of repeated times |

Derived from Binance Vision data. Binance does not endorse this work. These tables are CC BY-NC-SA 4.0.

<!-- benchmark:end -->

</details>

## What it does not show

- These are planted faults on six days of three pairs. The shares do not measure how many unknown errors it would find in other files.
- A lead is a row to check, not an error. A sound file gives about one lead per 10,000 rows too.
- It reads Binance's file layout only; other data has to be converted first. The rules expect trade ids that rise by one. Where ids skip, the rows beside the skip fail; where they skip all along, every row fails and the detector has nothing to learn from. Removed and doubled rows, 11 of the 39 points of the single-file rules, are caught by that rule alone.
- Learning (`audit --learn`) needs at least two days. Few trades give weaker leads, and a neighbour of the damaged row can outrank it. With two or three days, one damaged day can decide the price step that the detector works in; with more, it is outvoted. Where no training day of a pair shows a step, copied prices are nearly invisible.
- The check of whole days says that a day differs from the pair's other days, not that it is damaged. In the benchmark undamaged days scored 0.88 to 1.00, where 1 means that a model can always tell the day apart.
- With the trades file alone, the rules do not notice a file that lost five minutes or less at its start or end. They also pass a wrong side, and a plausible wrong price or quantity whose quote amount was changed to match.
- With all three files, some things are still not checked: the numbers of the aggregated trades, the best-match columns, the candles' closing times and last column, the order of rows in those two files, and a candle's opening time moved within its own minute.

## Install

Python 3.11 or later. It was built on a Mac, and every upload is tested on Linux and Windows with Python 3.11, 3.12 and 3.14. It is not on PyPI, so install it from a copy of this repository, in a virtual environment:

```
git clone https://github.com/gwbertucci/tickaudit.git
cd tickaudit
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The agent server also needs `pip install "mcp>=2,<3"`. On a Mac, LightGBM, which the detector uses, may ask for the OpenMP library: `brew install libomp`.

## Commands

```
tickaudit fetch                               # download the files used here
tickaudit audit data/binance-vision           # check them against the rules
tickaudit audit data/binance-vision --learn   # the same, then the leads and the check of whole days
tickaudit score data/binance-vision           # run the benchmark again
```

`fetch` downloads 30 pair-days (a pair-day is one pair on one day), about 650 MB, and checks each file against the SHA-256 sum that Binance publishes. Other files need the same layout: `spot/daily/trades/PAIR/PAIR-trades-DAY.zip` or `.csv` and, if you have them, `spot/daily/aggTrades/PAIR/PAIR-aggTrades-DAY` and `spot/daily/klines/PAIR/1m/PAIR-1m-DAY` (the candles). The files have no header line. Where a `.zip` and a `.csv` of one name lie side by side, only the `.zip` is read.

An audit writes into `reports/`: `summary.md` in plain English, and tables of every rule's result, of the rows that broke one, and of the leads. A rule that could not be checked is reported as missing, never as passed. Six files in that folder are replaced, or removed where the audit does not make them: `ledger.csv`, `rules.csv`, `flags.csv`, `summary.md`, `leads.csv` and `days.csv`. The exit status is 0 when the audit was done, even where rules failed; 1 when a pair-day could not be audited or has no trades file, or when learning or writing the report failed; 2 for wrong use, which includes a folder that cannot be listed or has no trades file at all, and too few days to learn from.

On a laptop with 11 cores and 18 GB, `audit --learn` on everything that `fetch` downloads took 17 minutes, with at most 6.4 GB in the largest process, and the benchmark took 40 minutes. While it runs, `score` needs about 1.3 GB in its output folder.

The tests run offline on small made-up files: `pip install ".[test]"`, then `python -m pytest tests`.

## For AI agents

`tickaudit serve --data DIR --reports DIR` lets an AI agent run audits and read them over MCP (the Model Context Protocol, a standard way to give agents tools). It never changes a data file, and writes only in the reports folder, which must be outside the data folder. The tools:

- `list_days`: the pair-days in the data folder, and which files each has
- `run_audit`: audit some or all of them, with or without the detector
- `read_summary`: a report in words
- `read_rules`: each rule's result on each pair-day, and what each rule checks
- `read_rows`: the rows that broke a rule, or the leads, a page at a time

Most clients start such a server from a configuration like this one (with a virtual environment, give the full path of `tickaudit` as the command):

```json
{
  "mcpServers": {
    "tickaudit": {
      "command": "tickaudit",
      "args": ["serve", "--data", "/path/to/data", "--reports", "/path/to/reports"]
    }
  }
}
```

Three agents that had only this server were tried, an anecdote and not a rate. Two judged six test days as the answer key wanted; neither called safe a damaged file that passes every rule that could run. The third sorted the flags of one file into its 18 planted faults, each within four rows, and counted one twice. The rules had found those faults; the agent read the report well.

## What audits of real files found

30 pair-days were audited as published: ETHUSDT, SOLUSDT and LTCUSDT on ten dates from 2023-03-24 to 2026-12-01, each with its aggregated trades and candles, 45,586,673 trades in all. None of the 11 rules was broken. The only thing listed as worth knowing was a stretch without trades of more than two and a half hours on 2023-03-24, the same in all three pairs: 152 minutes, for 80 of which the candle files have no candle and for 72 an empty one.

The rules were written after these same files had been measured, so this shows that the files are consistent, not how the rules do on unseen ones. The benchmark's files are among them, so the rules' 0.00 false alarms above show no more than that. The detector was run on them afterwards: `--learn` gave 4,542 leads, about one per 10,000 rows, as it gives on any file. They were then looked through: none was shown to be a wrong record. About two thirds are price jumps, many from the crash of 10 October 2025. The detector gave no lead on eight bursts of about $8 million each, the strangest trades in the files. The kit has not yet found a real error.

## How it was built

I directed this project, and Claude wrote the code. I approved the design, the plan and every commit. A second Claude, which had written none of the code, reviewed each step and broke things on purpose to see whether the tests noticed. The reviews found a stray quotation mark that made the reader drop trades without a word, and one damaged training day that cut the share of moved prices the detector found from 79% to 2%. A review also pointed out that the first scoring rule gave too few leads for the faults planted. At most 42% could have been caught, on average, by any method, so the rule was changed before the benchmark was run.

The build record holds the [design](docs/build-record/design.md), the [plan](docs/build-record/plan.md), [what each review caught](docs/build-record/reviews.md) and [how each published number was checked](docs/build-record/numbers.md), with what was not checked.

## Data, credit and licences

The trades come from [Binance Vision](https://data.binance.vision), Binance's public archive. Binance does not endorse this work. No raw file, extract or trained model is in this repository.

The code is under the [MIT licence](LICENSE). The tables and numbers derived from the data are under [CC BY-NC-SA 4.0](DATA-LICENCE.md).
