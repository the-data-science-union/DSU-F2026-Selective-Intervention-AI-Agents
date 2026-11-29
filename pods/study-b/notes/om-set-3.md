# Study B, set 3: collection note (Om)

Neither intervention looked like a rescue on set 3, but the descriptive split is not the estimate and should not be read as one. Runs where T1 reflect fired won 51% (n=41); runs where T2 rollback fired won 44% (n=43); the set as a whole won 57.6% (38/66). Those three numbers are not comparable to each other, for a reason that took most of a day to pin down and is the main thing worth carrying into the analysis: in a micro-randomized trial the untreated runs are not a control group. See "Why there is no control group" below before using any of these figures.

The randomization itself is clean. Across the 719 decision points where a coin was actually flipped, arms came out 84.98% / 7.23% / 7.79% against a design of 85 / 7.5 / 7.5 — an observed intervention rate of 15.02% against the preregistered 15%, z = +0.02. Interventions landed at 26 distinct steps spanning step 3 to step 171, so the timing variation H3 needs is present.

The model proposed a command the game would not accept on 9.6% of steps, inside the 3–30% calibration window and close to Ved's 9.5% on Study A set 1.

## Success rate

38 of 66 tasks won, 57.6% ±12 points, inside the 40–70% window and close to the pilot's 58%. Median `steps_used` is 163, and **28 of 66 runs (42%) hit the 300-step cap** — every one of those is a loss. The minimum is 2 steps, so some tasks are nearly free wins.

Cost was **$0.3672** for the set at $0.05/M tokens, from 7,066,848 input and 277,468 output tokens. Output is 3.8% of the total. All 66 tasks are `medium` tier, so this set says nothing about difficulty scaling.

## Why there is no control group (read this before analysing)

My first validation run **failed** the set on a check I had written myself: "untreated runs should not win 100%". The untreated runs won 9/9. That check was wrong, and the data was right.

With roughly 55 decision points per run at p=0.15, the chance a run is never treated is 0.85^55 ≈ 1e-4. So a run escapes treatment only by **finishing before the coin has many chances to land** — and that is exactly what the data shows: untreated runs have a median length of **10 steps** against **271** for treated runs. Every untreated run is a short run, and short runs are the easy wins.

"Ever-treated vs never-treated" is therefore length-biased by construction, and no sample size repairs it. An MRT is identified **within** a run at the decision point, comparing arms drawn under known probabilities — which is what `rand_prob` is for. Anyone who groups by "was this run ever treated" will recover the run-length distribution and call it a treatment effect.

I removed that check and replaced it with the one that actually tests the design: the observed treatment rate against p=0.15 with a binomial z, plus the requirement that every decision row carry its own arm's marginal probability.

## What surprised me

- **`rand_prob = 1.0` is correct, not a bug.** 3,067 decision-point rows carry it. That is the intervention cap doing its job: once a run has used its 2 interventions, `sample_intervention` must return `(T0_CONTINUE, 1.0)` because continuing is then certain, not a coin toss ([study_b.py:77](../../../src/si/studies/study_b.py#L77)). My validator did not know about the cap, counted those rows as coin flips, and reported the treatment rate as 2.9% instead of 15.02%. **Exclude `rand_prob == 1.0` before measuring anything about the randomization**, and keep those rows for the IPW weights.
- **51 of 66 runs hit the intervention cap of 2.** Only 6 runs got exactly one intervention. The cap, not the coin, is what limits treatment in most runs — worth remembering when reasoning about dose.
- **Interventions cluster early.** 18 of the 26 distinct intervention steps are at or below step 54, because a decision point every 3 steps means a long run exhausts its cap long before it ends. H3's "late excursion" cell is thin here: the latest intervention in the whole set is step 171, and nothing fires in the last 129 steps of any capped run.
- **Invalid proposals do not grow over a run.** The rate sits between 8.2% and 10.9% in every 50-step window from 1 to 300. It varies by task instead: 0% (`task_2136`) to 25% (`task_2182`), median 8%. Same pattern Ved found on Study A.
- **Stalls are valid-command loops, so `proposed_valid` will not find them.** `task_2178` ran `examine type M chest` **191 times**; `task_2151` ran `examine TextWorld style chest` 147 times; `task_2170` ran `examine gateway` 136 times. These are legal commands, so the invalid-action signal stays low while the run is completely stuck. A stall detector needs repetition plus score progress.
- **Prompt size is flat.** Mean `tokens_in` is 609–626 per step across every window, because the agent keeps only its last 8 turns (`max_history=8`). Raising the step cap scales cost linearly. The same limit plausibly feeds the loops above: by the time `task_2178` had examined that chest 20 times, it could no longer see that it had.

## What is wrong with the data I produced

1. **Only `medium` tasks.** Set 3's partition is all `medium`, so no tier comparison is possible from this set alone.
2. **The late-intervention cell is thin.** Nothing fires after step 171 (see above). H3 on this set can speak to early-vs-middle, not early-vs-late. Testing a late excursion needs a higher cap or decision points that start later.
3. **`steps_used` is absolute** — no branch-point offset to add, and the `>= 300` test correctly identifies capped runs. This is now true of Study A continuations as well: `driver.py:456` records `steps_used=step`, the absolute step number. Ved's set-1 note describes the old relative convention, which was fixed in `e4b64f4` and his set re-collected; I verified all 469 of his outcomes now satisfy `steps_used == max(step)` with 0 mismatches. **Adding a branch-step offset today would introduce the bug his note warns about**, so read that point as history, not as current guidance.
4. **21 rows (0.18%) have `proposed_action = None`.** That is the unparseable-reply tier: no `Action:` line in the model's output. `proposed_valid` is `False` on all of them, which is correct — do not treat these as invalid *actions*, they are missing ones.
5. **This set was collected across three process restarts** (the store is append-only and resume is keyed on outcome rows, so the data is intact — 66 distinct tasks, no duplicates, trace and outcomes in exact agreement). Two restarts were infrastructure, one was my own harness; both are fixed in the repo now. The collected rows are unaffected.

## What I would check with more budget

Make the decision-point rule adaptive instead of every-3-steps: trigger on three repeats of the same command with no score change, which is what the `task_2178` loop looks like from step ~20 onward. The current rule spends its whole intervention budget in the first 50 steps, which is precisely where the agent is least stuck. That would also populate the late-excursion cell H3 needs.
