# How the published numbers were checked

"The controller" is the AI agent that led the build; of the kit's code it wrote the change to `silence`. "The reviewer" is another agent that had written none of it. A check is called independent only as far as it says.

**Blind recount: not yet done.**

## The benchmark (`docs/benchmark/`)

The scored run was made once, on 24 December 2026, with seed 0. It took 2,400 seconds. The table is published as it came out. The run was then repeated with the same seed and the same code, the sentences of the page aside, only to save each row's score for the blind recount; its `benchmark.json` came out byte for byte the same. After the last review had changed the code, the whole benchmark was run once more, with the same result.

While the scored run went on, the sentences on the page were made clearer, before anyone had seen a result. `benchmark.md` was then written again from the run's `benchmark.json`. All 44 table lines are the same in both, and a test compares the page with the JSON.

| Numbers | How they were checked | By whom |
| --- | --- | --- |
| What was planted | On all 18 files, every changed row lies in the record of planted faults, and every fault changed something. Own checker, matching rows by trade id | reviewer |
| Counts by kind: single-file rules, cross-file rules, z-score | Counted again on all three pairs with a second program | controller |
| Counts by kind: detector, two seeds, rules and detector | Counted again on LTCUSDT and SOLUSDT with the same program. For ETHUSDT, only that the pairs add up to the totals | controller |
| Counts by kind: kind unseen | Two of the eleven models trained without some edits, on LTCUSDT | controller |
| The rules' false alarms in the damaged copies, which are not in the JSON: 1,838 per 10,000 undamaged rows for the cross-file rules (`candle_values` alone 1,838, `agg_values` 5), 0.00 for the single-file rules; and that all 180 wrong quote amounts are caught by the cross-file rules only through the minute they fall in | Each counted from the rule flags of the repeat run, with a script of their own | reviewer, controller |
| Totals over all kinds, in the README | Summed from the JSON by a test; the sums made by the controller and by the reviewer of the README agree | the test suite, controller, reviewer |
| The 95% intervals, and each kind's sum over the three pairs | All 144 intervals and all 144 sums computed again from the counts in the JSON. None differed | reviewer |

The second program was written before its author had seen the kit's scoring code. It uses the kit's own planting, rules, features, training, z-score and price step, so it checks the counting and not those parts. For the z-score, that means that its counts were checked and its formula was not. It recomputed 470 counts of the scored run.

**The one difference.** For SOLUSDT, `interpolated`, two seeds, it found 10 of 60 faults where the table counts 9. The kit sets that level from a sample of 500,000 untouched rows; the second program had used all of them. With the kit's sample it finds 9 too. The published number stands.

### Checked only on the trial

Before the scored run, the benchmark was tried on six other files: LTCUSDT and SOLUSDT on 2023-03-24, 2024-12-31 and 2025-01-01.

- The controller's program recomputed 375 counts and rates of the trial, with the false alarms and the line on the leads file. None differed.
- The reviewer counted the trial table again from the raw scores, the isolation forest included and the cross-file column left out. None differed.

### Not checked on the scored run

- the detector's counts for ETHUSDT, beyond the sum
- nine of the eleven models behind "kind unseen", and the other two outside LTCUSDT
- the isolation forest
- the line on the leads file: 1,766 leads, 1,188 of them away from every fault, 563 faults held, 1,360 at most
- the table of the day check. The calculation itself was checked earlier: the review of `audit --learn` worked out the scores of six real files, not the benchmark's, a second time, and they agreed
- the false alarms in the table: no second count of them is on record for this run

## The real files

- **45,586,673 trades in 30 pair-days, no rule broken, one stretch without trades on 2023-03-24.** This is the kit's own audit, run by the controller several times and once more before the README was written. Every price and amount that the reader gave was compared with a second way of reading the same text, written by the builder. The four cross-file rules were also written a second time by the reviewer and agreed on made-up days, not on these files.
- **152 minutes, 80 without a candle and 72 with an empty one.** From the note of the rule `candle_minutes`. The candles were counted before any rule was written ([design](design.md), section 2): 1,360 instead of 1,440, 72 of them empty.

## Not run

Everything was run on Python 3.12 on one Mac. No run is on record on Python 3.11, on Linux or on Windows, or of a whole `fetch`.

The kit was also installed from a clone into an empty environment, which brought newer libraries (pandas 3.1.2 instead of 2.2.3, numpy 2.5.5, pyarrow 27.0.0, scikit-learn 1.10.0). All tests passed there but the three that are skipped without a list of private words. The audit of the 30 pair-days, and the leads and day scores of three of them, came out the same byte for byte. The benchmark was not run there.

## Other numbers in the README

A test (`tests/test_repository.py`) holds the README's numbers to the JSON and the code, and fails on a number it does not know. It sees only numbers written in digits. The ones it can only list are those of the real files above, and these:

| Number | Source |
| --- | --- |
| 40 minutes, 11 cores, 18 GB | the clock of the scored run, and the computer it ran on. Its peak memory was not recorded |
| 17 minutes, 6.4 GB, 4,542 leads | the controller's two runs of `audit --learn` on all 30 pair-days, 45,586,673 trades: 1,009 and 1,042 seconds, no failure, days scored 0.92 to 1.00, and all six files the same byte for byte. The memory is that of the largest process at its peak, measured in the second run only |
| two thirds price jumps, eight bursts of about $8 million | the controller's look through the leads after a third run, which gave 4,542 again. It was an exploration: the types were set after the features were known, nobody has repeated it, and its scripts are not in the repository. 3,079 leads are price jumps, 2,076 of them on 2025-10-10. The bursts are groups of 27,948 to 45,870 ETHUSDT trades with one time stamp, between 21:54:59 and 22:04:22 UTC that day, worth 8.07 to 8.45 million USDT each. The trades, aggregated trades and candles agree on all of this, and there was no second source, so an error that Binance repeats in all three would not have shown |
| about 1.3 GB | the sizes of the 18 copies with faults that `score` keeps while it runs, added up by the reviewer |
| about 650 MB | the sizes of the 90 files that `fetch` downloads |
| from 79% to 2% | the reviewer's trial of the detector: LTCUSDT, one training day, two seeds, random edits |
| the three trials with agents | the controller's comparison of their answers with the answer key. Three runs, not repeated |
| one lead per 10,000 rows | the detector's setting |
