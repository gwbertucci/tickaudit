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
