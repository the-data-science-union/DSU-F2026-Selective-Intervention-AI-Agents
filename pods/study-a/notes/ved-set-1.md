# Study A, set 1: collection note (Ved)

Neither intervention rescued runs on average on set 1, though the paired design caught single rescues. Paired by branch point, T1 reflect scored 4.5 points below T0 (±6.8) and T2 rollback scored 7.5 points below (±7.1). At 112 of 134 branch points, T1 and T0 ended the same way. The model proposed a command the game would not accept on 9.5% of steps, inside the 9–27% calibration range.

This set was re-collected on `2002c6b` so the trace carries `proposed_action` and `proposed_valid`. The re-run replayed every reply from `llm_cache` with zero new API calls. All 469 outcomes, all 55,000 executed actions and all token counts match the first collection exactly; only the two new columns differ.

## Success rate

The baseline won 41 of 67 tasks, which is 61% ±12 points. That is inside the 40–70% window and close to the pilot's 58%. Across all 469 outcome rows (67 baselines plus 402 continuations) the rate is 49%, but those rows are not independent: each task contributes seven. All 26 failed baselines and all 211 failed continuations ran to the 300-step cap. No run ended early.

## What surprised me

- **The textbook stall is in this set, and one intervention rescued it.** The `task_2001` baseline proposed `open coffer` 25 times after the coffer was already open; 44% of its proposals were rejected. At the step-25 branch point, T0 ran to the 300 cap and lost, while T1 won in 44 more steps and T2 won in 6. Averages hide cases like this one.
- **Invalid proposals do not grow over a run.** The rate holds between 8.5% and 10.3% in every 50-step window from step 1 to step 300. It varies by task instead: from 0% (`task_2031`) to 30% (`task_2001`), median 9.5%.
- **Not every stall shows up as invalid proposals.** The `task_2020` baseline ran `examine chest` 192 times in 300 steps, every one a valid command, and only 2.3% of its proposals were rejected. A stall detector needs repetition and score progress as well as `proposed_valid`.
- **Random branch points miss stall onsets.** `task_2020`'s loop began at step 2, and its branch points fell at steps 99 and 257. All six continuations failed.
- **Wins have a long tail.** Half of the winning baselines finished by about step 60, but 8 of 41 finished after step 150, and one won at step 300. A give-up rule at step 150 would write off about 1 in 5 real wins.
- **Late interventions looked worse, not better.** T2 scored 12 points below T0 at late branch points and 3 points below at early ones. That is the opposite of H3. Each half has 67 branch points and I did not compute error bars, so treat it as a hint.
- **Prompt size stays flat.** `tokens_in` holds at about 620 per step from step 1 to step 300, because the agent keeps only its last 8 turns (`max_history=8`). Raising the step cap therefore scales cost linearly. The same limit may feed stalls: by step 10 of `task_2020`, the agent could no longer see that it had already examined the chest several times.
- **Cost:** $1.80 for the set, $0.027 per task. Output tokens were 3.7% of the total.

## What I would check with more budget

Branch at the start of a stall instead of at random points: for example, after three rejected proposals of the same command, or five identical actions with no score change. Then compare T1 and T2 at that point. `task_2001` suggests interventions can rescue a stuck run, and the current rule rarely samples that moment.

## What is wrong with the data I produced

1. **`valid_action` is still `True` on every row.** It checks the command that ran, which the harness has already substituted. Use `proposed_valid` for the invalid-action signal. 124 rows have no Action line at all (`proposed_action` is `None`, `proposed_valid` is `False`).
2. **The Part 4 check cell writes test data into `results/`.** It runs the first task at `max_steps=30` and appends the result, and collection then skips that task because it is marked done. Every rerun of the cell appends another copy. I found three 30-step copies of `task_2000`, removed them with a script that filters on `task_id`, and commented the cell out. Sets 2 and 3 should check `task_2067` and `task_2134`. "Restart Kernel and Run All" in Part 8 would add the copy again.
3. ~~**Continuation `steps_used` counts from the branch point.**~~ **No longer true — do not add the branch step.** This described the pre-`e4b64f4` behaviour. The set was re-collected on `2002c6b` and `driver.py` now records the absolute step reached, so `steps_used >= 300` correctly identifies capped continuations. Verified across all three Study A sets: `steps_used == max(absolute step)` on 1,388 of 1,388 outcomes, 0 exceptions, and 0 matching the relative convention. Adding the branch step now would double-count it.
4. **Baselines are stored as `arm 0`.** `groupby("arm")` mixes the 67 baselines into T0. Filter on `branch_id.notna()` before comparing arms.
5. **No W&B run.** `init_run` returned "the provided API key cannot access this resource" for `si-collection`, so I collected with W&B disabled. The rows on disk are complete.

My `choose_branch_points` (A7) passes all eight A7 tests and is in `src/si/studies/study_a.py` on my machine, uncommitted. Pod A should agree on which PR carries the change to that file.
