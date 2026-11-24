# Study A, set 1: collection note (Ved)

Neither intervention rescued runs on set 1, and the `valid_action` column cannot show the stalls this project studies. Paired by branch point, T1 reflect scored 4.5 points below T0 (±6.8) and T2 rollback scored 7.5 points below (±7.1). At 112 of 134 branch points, T1 and T0 ended the same way. `valid_action` is `True` on all 55,000 trace rows, because the harness swaps an invalid proposal for an admissible command before the row is logged.

## Success rate

The baseline won 41 of 67 tasks, which is 61% ±12 points. That is inside the 40–70% window and close to the pilot's 58%. Across all 469 outcome rows (67 baselines plus 402 continuations) the rate is 49%, but those rows are not independent: each task contributes seven. All 26 failed baselines and all 211 failed continuations ran to the 300-step cap. No run ended early.

## What surprised me

- **One stall ran almost the whole task.** The `task_2020` baseline tried `unlock chest with latchkey` at step 1, then ran `examine chest` 192 times in 300 steps, and its score never moved. Its branch points fell at steps 99 and 257, so all six continuations started deep inside the loop, and all six failed. Random branch points can miss the moment a stall starts.
- **Wins have a long tail.** Half of the winning baselines finished by about step 60, but 8 of 41 finished after step 150, and one won at step 300. A give-up rule at step 150 would write off about 1 in 5 real wins.
- **Late interventions looked worse, not better.** T2 scored 12 points below T0 at late branch points and 3 points below at early ones. That is the opposite of H3. Each half has 67 branch points and I did not compute error bars, so treat it as a hint.
- **Prompt size stays flat.** `tokens_in` holds at about 620 per step from step 1 to step 300, because the agent keeps only its last 8 turns (`max_history=8`). Raising the step cap therefore scales cost linearly. The same limit may feed stalls: by step 10 of `task_2020`, the agent could no longer see that it had already examined the chest several times.
- **Cost ran six times the estimate.** The set cost $1.80 against the ~$0.30 in `COLLECTION_PHASE.md`, likely because Study A plays seven runs per task. Output tokens were 3.7% of the total.

## What I would check with more budget

Branch at the start of a stall instead of at random points: for example, after five identical actions with no score change. Then compare T1 and T2 at that point. That tests the question the project cares about, which is whether an intervention rescues a stuck agent, and the current rule rarely samples that moment.

## What is wrong with the data I produced

1. **`valid_action` is always `True`.** `parse_reply` only returns admissible commands, and on a parse failure `act()` substitutes a random admissible one (`react.py:272`). That makes `action in offered` (`rollout.py:159`) true on every row. Q3 reads 0% for every member, and the supervisor gets no stuck signal from this column. I reported it to the lead.
2. **The Part 4 check cell writes test data into `results/`.** It runs the first task at `max_steps=30` and appends the result, and collection then skips that task because it is marked done. Every rerun of the cell appends another copy. I had three 30-step copies of `task_2000`. I removed every `task_2000` row with a script that filters on `task_id` (the originals are backed up in `outputs/`), then reran it at 300 steps. Sets 2 and 3 should check `task_2067` and `task_2134`. "Restart Kernel and Run All" in Part 8 would add the copy again.
3. **Continuation `steps_used` counts from the branch point.** A capped continuation that branched at step 99 shows `steps_used = 201`. The notebook's `steps_used >= 300` test labels every failed continuation as "ended early". Add the branch step (the `-s<N>-` part of `branch_id`) before comparing.
4. **Baselines are stored as `arm 0`.** `groupby("arm")` mixes the 67 baselines into T0. Filter on `branch_id.notna()` before comparing arms.
5. **No W&B run.** `init_run` returned "the provided API key cannot access this resource" for `si-collection`, so I collected with W&B disabled. The rows on disk are complete.

My `choose_branch_points` (A7) passes all eight A7 tests and is in `src/si/studies/study_a.py` on this branch. Pod A should agree on which PR carries the change to that file.
