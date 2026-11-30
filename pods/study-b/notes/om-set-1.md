# Study B, set 1: collection note (Om)

Set 1 is a harder partition than set 3, and the descriptive arm split again points the wrong way: runs where T1 reflect fired won 47% (n=43), runs where T2 rollback fired won 35% (n=49), and the set as a whole won 47.8% (32/67). **None of those three numbers is a treatment effect**, for the reason set 3's note works through at length and this set reproduces almost perfectly — see "The control group is still not a control group" below. Read that before using any figure here.

The randomization is clean. Across the 856 decision points where a coin was actually flipped, arms came out 86.21% / 5.84% / 7.94% against a design of 85 / 7.5 / 7.5 — an observed intervention rate of 13.79% against the preregistered 15%, z = −1.00. That is ordinary sampling noise, not a fault. Interventions landed at 28 distinct steps from step 3 to step 114, and all 67 tasks drew distinct seeds.

The model proposed a command the game would not accept on 9.3% of steps, inside the 3–30% calibration window and almost identical to set 3's 9.6% and Ved's 9.5% on Study A set 1.

## Success rate

32 of 67 tasks won, **47.8% ±12 points** — inside the 40–70% window, but a full 10 points below set 3's 57.6%. The sets are disjoint partitions of the same 200 `medium` tasks, so this is a partition-difficulty difference, not a methods change: nothing about the pipeline differed between the two runs except `SET_INDEX`.

The cap is where that difference lives. **35 of 67 runs (52%) hit the 300-step cap**, against 42% on set 3, and **every capped run is a loss** (0/35 succeeded). Wins have a median of 97 steps and 95% of them finish by step 239; losses have a median of exactly 300. So the distribution is close to bimodal: a task is either solved within ~240 steps or not at all. The cheapest win took 5 steps.

Cost was **$0.4556** for the set, from 8,578,876 input and 333,069 output tokens. Output is 3.7% of the total. All 67 tasks are `medium`, so this set says nothing about difficulty scaling.

## The control group is still not a control group

Set 1 reproduces set 3's trap with an even sharper split, so it is worth restating with this set's numbers:

- **5 untreated runs**: median **14** steps, **100%** won.
- **62 treated runs**: median **300** steps, **44%** won.

Taken at face value that reads as "intervening halves your success rate." It is an artifact. With a decision point every 3 steps at p=0.15, a run avoids treatment only by **finishing before the coin gets many chances to land** — and the five untreated runs are exactly the near-instant wins. Every untreated run here is a short run, and short runs are the easy tasks.

"Ever-treated vs never-treated" is length-biased by construction and no sample size repairs it; with n=5 on one side it is also just noise. An MRT is identified **within** a run at the decision point, comparing arms drawn under known probabilities, which is what `rand_prob` is for. The same warning applies to the T1-vs-T2 split quoted at the top: a run reaches the second arm only by surviving long enough to be sampled again.

## What surprised me

- **The cap binds harder than the coin, even more than on set 3.** 56 of 62 treated runs hit the intervention cap of 2; only 6 got exactly one. And 3,779 decision rows carry `rand_prob = 1.0` — those are correct ([study_b.py:77](../../../src/si/studies/study_b.py#L77)): once a run has spent its 2 interventions, continuing is certain, not a coin toss. **Exclude `rand_prob == 1.0` before measuring anything about the randomization** and keep those rows for the IPW weights. Counting them as coin flips is what made a valid set look broken on set 3.
- **Nothing intervenes after step 114, in a set where the median loss is 300 steps.** All 28 distinct intervention steps fall in 3..114, and 91 of 118 treated rows are at or below step 40. So in a capped run, the supervisor spends its entire budget in the first third and is silent for the last ~190 steps — precisely the stretch where the agent is most stuck. **H3's late-intervention cell is unusable on this set**, worse than set 3 (which at least reached step 171). This is a property of the design, not the data: decision points every 3 steps plus a cap of 2 guarantees early exhaustion.
- **Stalls are valid-command loops, so `proposed_valid` cannot see them.** `task_2020` ran `examine chest` **184 times**; `task_2037` ran `look` 173 times; `task_2058` ran `examine type F box` 172 times; `task_2040` ran `examine Henderson's style chest` 167 times. All legal commands, so the invalid-action rate stays near 9% while the run is completely frozen. A stall detector needs repetition **plus** absence of score progress.
- **Invalid proposals do not drift over a run.** The rate sits between 8.5% and 9.9% in every 50-step window from 1 to 300. It varies by task instead: 0% to 24% (worst `task_2033`), median 9%. Same shape as set 3 and as Ved's Study A set.
- **Prompt size is flat** at 606–624 mean `tokens_in` per step across every window, because the agent keeps only its last 8 turns (`max_history=8`). Cost scales linearly in the step cap. That same window plausibly causes the loops above: by the time `task_2020` had examined that chest 20 times, it could no longer see that it had.

## What is wrong with the data I produced

1. **Only `medium` tasks.** No tier comparison is possible from this set alone.
2. **The late-intervention cell is empty past step 114** (see above). H3 on this set can speak to early-vs-middle only. Testing a genuine late excursion needs a higher cap, later-starting decision points, or an adaptive rule.
3. **Untreated n = 5.** Any between-run contrast on this set is both biased and underpowered. Do not use it, even as a sanity check.
4. **26 rows (0.19%) have `proposed_action = None`** — the unparseable-reply tier, no `Action:` line in the model's output. `proposed_valid` is `False` on all of them, which is correct: these are missing actions, not invalid ones.
5. **`steps_used` is absolute**, so the `>= 300` test correctly identifies capped runs and no branch offset should be added. (Study A continuations now follow the same convention: `driver.py:456` records the absolute step. Ved's set-1 note describes the older relative convention — read it as history, not guidance.)
6. **Collected in one unattended pass** against the live endpoint while a Study A collection shared it, with `LLM_RETRIES=40`. No restarts and no 429 failures; the append-only store confirms 67 distinct tasks with no duplicates and trace/outcome task sets in exact agreement.

## What I would check with more budget

Same recommendation as set 3, now with stronger evidence: make the decision-point rule **adaptive** rather than every-3-steps. Trigger on three repeats of the same proposed command with no score change — which is exactly what the four stall loops above look like from step ~20 onward. The current rule spends its whole budget before step 115 while 35 runs grind to step 300, so the interventions never reach the runs that need them. That one change would both target the failures and populate the late cell H3 needs.

Worth pairing with a cheap descriptive check once set 2 lands: whether the capped-run fraction (42% on set 3, 52% here) tracks anything about the task definitions, or is just partition noise at n≈67.
