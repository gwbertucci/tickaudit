# What the reviews caught

The kit was built in ten tasks. For each one, the **builder** (an AI agent) wrote the tests and the code, and the **reviewer** (another agent, which had written none of it) tried to break them. The **controller** (a third agent) wrote the rulings that both worked under and made checks of its own. The **owner**, a person, approved the design, the plan and every commit.

Builders and reviewers also planted damage in the code to see whether a test would fail. Where a damage that mattered passed, the tests were changed. A few small gaps were left.

Below is what the reviews caught, and what was left as it is. A few points had been raised before by the builder or the controller, and are marked. The small findings are left out. The [plan](plan.md) is the approved one, with two dated changes and a note on the scored run added on 24 December 2026. Where a decision below differs from it, the decision holds.

## 1. The exact reader

- A stray quotation mark in a file made the reader skip every line up to the next one, without a word: three of six trades came back. Such a file is now refused.
- The test for files with a header could not fail. It looked for the word "header" in a message that also held the test's own folder name.
- Amounts with more than eight decimals were rounded in silence. The builder had noted this in its report. The plan's sentence on reading large values through Python's `Decimal` no longer holds: every amount is now read as an exact decimal, and one that does not fit is refused.
- The second review found that the library's exact parser misreads some amounts written with an exponent: 1.0000000000000000000e-30 became 2,000,000,000. That form is refused too.
- Left: a file cut exactly at the end of a line looks complete to the reader. Only the rules can notice it.

## 2. The single-file rules

- One wrong price could turn `quote_amount` from "fail" into "could not be checked", which hid the fault. The controller's own ruling had asked for that. The rule now compares exactly and infers nothing.
- `grid` failed sound rows where one round value dominates: three prices of 0.9999 among 10,000 of 1.0000. A coarse step now needs ten different values on it.
- The builder pointed out that a slow path the controller had asked for, for very large numbers, could only ever give one answer. It was removed.
- Left: on a day under 1,000 rows one odd value is enough to change the step that `grid` finds. A looser limit would fail sound rows on thin pairs, so the note says it instead.

**The change to `silence`.** As designed, the rule looked only between trades, so a trades file cut short went unnoticed. The owner agreed to count the time from midnight to the first trade and from the last trade to midnight. The controller wrote that change. Its review found that a file with no trade inside its day got a pass. It now says that it could not be checked.

## 3. The cross-file rules

- The reviewer wrote the four rules a second time, in plain Python, and compared both on 49,000 made-up days. Every status agreed, but `agg_values` named incomplete rows on 4,385 days. One of the builder's tests had asked for that wrong answer.
- One wrong cell could give five million entries. Many wrong cells would have kept a rule busy for about 100 hours on a day of 12.6 million trades, by extrapolation; it now takes 21 seconds.
- A note gave 10 minutes without trades where there were 110.
- Left: a candle's opening time moved within its own minute cannot be seen.

## 4. The audit command

- One folder that could not be opened stopped the whole audit. It is now an error of the days concerned, and the others go on.
- An output folder that could not be written was noticed only after the audit had run. It is now tried first.
- The summary said "Audited: 2 pair-days" and "Failures: None" where neither file could be read.
- A trades folder that could not be listed lost its days without a trace. The audit now stops and names it.

## 5. The planted faults

- The reviewer's own checker found no mistake in the record of what was planted: 4,896 made-up plantings and all 18 real files of the benchmark.
- The tests accepted any one allowed choice. A version that only ever made prices ten times larger, never smaller, passed all 27 tests. They now ask for every choice.
- Planting refuses an output folder that is not empty, but let one through that was spelled by way of a folder that does not exist, and overwrote a file there. It now refuses that too.

## 6. The detector

- One damaged training day blinded the detector for its pair: it found 2% of the moved prices instead of 79%. The controller's ruling on the price step was wrong. The step now comes from the commonest one among the training days.
- That repair was also wrong for a day rounded to coarser steps than its pair's other days: 26% found instead of 89%. The controller had written that such a day would only have its distances rescaled. Each day is now read at the coarser of the two steps.
- The tests checked 7 of 93 inputs, and did not notice when the list of edits to leave out was ignored, which would have made the "kind unseen" column false. All 93 are now compared with a second, slow version.
- The reviewer looked for a shortcut or a leak between days and found none.
- Decided against: adding the neighbours of damaged rows to the training, though such a neighbour sometimes outranks the damaged row. On real files the gain would have been small, and it would have been a change made after seeing results.

**The change to what counts as caught.** As designed, each method was to be judged by its leads, one per 10,000 rows. With 180 faults planted in each file they would have competed for so few leads that no method could have caught more than 42% on average. The owner agreed to read every method at the level that one in 10,000 untouched rows exceeds. This was settled before any scored run. The trial run was also moved to other dates, so that nobody saw a detector's score on the benchmark days before the one run that counts.

## 7. The day check and `--learn`

- A count (how many of the trades around a lead are on its side) was printed as yes or no in 37 of 281 leads. The controller's own check had recomputed four other values and missed it.
- LightGBM installed but unable to load gave no usable message.
- A short day could score 0.13 to 0.27 where 0.5 was right, because scores of different models were pooled. They are now compared model by model. This was decided on made-up days.
- Left: ordinary days score high too, 0.85 to 1.00 in the builder's trial. The check was not tuned to hide that; its texts say what a high score does not mean.

## 8. The benchmark

- The page did not say that only the trades file was damaged. A reader would have concluded that the kit catches everything.
- The line on the leads gave a catch rate without its false alarms, against the project's own rule.
- Of the reviewer's 30 damages, 17 passed the tests. The made-up days were too small to give a lead, so several tests compared nothing with nothing. All 17 are now caught.
- The results could be written through a link, or be left half written.
- Left: so many planted rows can change the quantity step that `grid` finds. It happened on one day, and the page names it.

## 9. The server for AI agents

- If the reports folder was replaced by a link while an audit ran, the report went into the data folder. The check is now made just before writing.
- Text from a damaged file stood in the server's own sentences without quotes, so a file could have spoken to the agent as if it were the server. The builder had raised this for one of the tools. The text is quoted now.
- An empty table was read as a report that found nothing. A misspelled argument was ignored, so that a question about one pair audited all of them; the builder and the controller had seen this before the review. Both are refused.
- Two of the eleven lines that say what each rule checks were not true in rare cases.
- Three agents that had only the server were given test folders. After the first two, who judged every day right but had to guess what the rules check, each rule got a line of explanation, tables got filters, and the summary says that a pass is not proof. The third had the new texts.

## 10. The README, the data licence and this record

- The review found no wrong number in the tables, but several sentences that claimed too much. They were reworded.
- The README gave the detector's catch rate without saying that its level can only be set where the damage is known. It also did not say that the rules had been written after the same 30 pair-days were measured. Both now stand beside the results.
- This record credited the reviews with points that the builder or the controller had raised first. They are marked now.
- The repository's own tests failed for a user who had merely kept a report or data in the folder under a name of their own. The search for such files is now a check before a push, and does not run for a user.

## The kit as a whole

After the ten tasks, one more agent that had written none of the kit read all of it.

- A pair-day with candles or aggregated trades but no trades file was named nowhere, and the audit ended as if nothing were wrong. It is named now, and the exit status is 1.
- The README's first table gave the cross-file rules 0.00 false alarms beside 100% caught. The 0.00 came from the undamaged files. In the damaged copies these rules name 1,838 of every 10,000 undamaged rows. Both numbers now stand in the table.
- For a trades file audited alone that had lost its second half, the command's last lines said only "0 with failures". They now also count what was listed and what could not be checked.
- The README named one thing that the rules do not notice with all three files, as if it were the only one. It now lists those that the review found.
- In a file that counts time in milliseconds, a time far too large could wrap round to a right one and pass every rule. Such a file is refused now.
- Code that only the tests used was removed. On three real days the detector's leads and day scores were the same before and after, byte for byte. So was the whole benchmark.
- Left: one damaged candle file stops the rules that do not need it as well. The audit says so, and advises to move the file away.
