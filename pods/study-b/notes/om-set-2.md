# Study B, set 2: collection note (Om)

Set 2 completes Study B's 200 `medium` tasks. It behaves almost exactly like set 1: 46.3% success (31/67) against set 1's 47.8%, 54% of runs capped against 52%, an 8.7% invalid-action rate against 9.3%. The descriptive arm split again points the wrong way — T1 reflect 41% (n=46), T2 rollback 36% (n=47), set overall 46.3% — and again **none of those is a treatment effect**. See "The control group is still not a control group" in [om-set-1.md](om-set-1.md); this set reproduces the same bias with 7 untreated runs instead of 5.

The randomization is clean. Across the 744 decision points where a coin was actually flipped, arms came out 84.41% / 7.66% / 7.93% against a design of 85 / 7.5 / 7.5 — an observed intervention rate of **15.59% against the preregistered 15%, z = +0.45**. Interventions landed at 26 distinct steps from 3 to 165, and all 67 tasks drew distinct seeds.

Taken with the other two sets, the three independent randomization checks now read z = +0.02 (set 3), z = −1.00 (set 1), z = +0.45 (set 2). That is what a correctly implemented coin looks like across three runs.

## Success rate

31 of 67 tasks won, **46.3% ±12 points** — inside the 40–70% window, and statistically indistinguishable from set 1. **36 of 67 runs (54%) hit the 300-step cap, and every capped run is a loss** (0/36). Wins have a median of just **25** steps with 95% finishing by step 180; losses have a median of exactly 300. The cheapest win took 3 steps.

That bimodality is now the clearest cross-set finding in Study B: a `medium` task is either solved quickly or not at all. Set 3's win median was 163 and set 1's 97, against 25 here — the win-length distribution varies a lot by partition, while the *fraction* that win barely moves.

Cost was **$0.4213**, from 7,930,021 input and 310,429 output tokens, output 3.8% of the total.

## What surprised me

- **The cap binds, not the coin.** 56 of 60 treated runs hit the intervention cap of 2; only 4 got exactly one. 3,541 decision rows carry `rand_prob = 1.0`, which is correct ([study_b.py:77](../../../src/si/studies/study_b.py#L77)): once a run has spent its interventions, continuing is certain, not a coin toss. **Exclude `rand_prob == 1.0` before measuring anything about the randomization**; keep those rows for the IPW weights.
- **The late-intervention gap is a design property, now confirmed three times.** 86 of 116 treated rows fall at or below step 40, and 18 of 26 distinct intervention steps are at or below step 54. The last intervention in the whole set is step 165, in a set whose median loss runs to 300. Set 3 stopped at 171, set 1 at 114, set 2 at 165 — so across all 200 tasks, **nothing has ever intervened in the last third of a capped run**. H3's late-excursion cell cannot be estimated from Study B as collected. A decision point every 3 steps with a cap of 2 guarantees the budget is spent early; fixing this needs a rule change, not more data.
- **Stalls are valid-command loops.** `task_2095` ran `examine Canadian locker` **155 times**; `task_2101` ran `go west` 136; `task_2093` ran `go north` 132; `task_2122` ran `examine safe` 132. All legal commands, so the invalid-action rate stays near 9% while the run is frozen. Any stall detector needs repetition **plus** absence of score progress — `proposed_valid` will never see these.
- **One real difference from set 1: the invalid rate jumps at the cap.** It sits at 8.0–9.6% in every 50-step window up to 250, then **16.7%** in the 300 bucket. That bucket is thin (only capped runs reach it), so treat it as a hint rather than a finding, but it is consistent with runs degrading as they exhaust the environment rather than failing at a constant rate.
- **Prompt size is flat** at 609–620 mean `tokens_in` per step, because the agent keeps only its last 8 turns (`max_history=8`). Cost scales linearly in the step cap, and that same window plausibly causes the loops above.
- **Per-task invalid rates spread wider than set 1's**: 0% to 31% (worst `task_2067`), median 6% against set 1's median 9%.

## What is wrong with the data I produced

1. **Only `medium` tasks.** True of all three sets, so Study B as a whole says nothing about difficulty scaling. This is now a property of the pooled dataset, not of one partition.
2. **No usable late-intervention stratum** (see above). This is the most important limitation in Study B and it is structural.
3. **Untreated n = 7.** Any between-run contrast on this set is biased *and* underpowered. Pooling all three sets gives 21 untreated runs out of 200 — still length-biased, so pooling does not fix it.
4. **22 rows (0.17%) have `proposed_action = None`** — the unparseable-reply tier, no `Action:` line. `proposed_valid` is `False` on all of them, correctly: missing actions, not invalid ones.
5. **`steps_used` is absolute**, so `>= 300` correctly identifies capped runs and no branch offset should be added.
6. **Collected in one unattended pass** against the live endpoint while a Study A collection shared it (`LLM_RETRIES=40`). No restarts, no 429 failures; 67 distinct tasks, no duplicates, trace and outcome task sets in exact agreement.

## What I would check with more budget

The recommendation from sets 3 and 1 now has evidence from all 200 tasks behind it, so it should be the next methods change rather than a suggestion: **make the decision-point rule adaptive**. Trigger on three repeats of the same proposed command with no score change — exactly what the four stall loops above look like from step ~20 onward. The current every-3-steps rule spends its entire budget before step 60 in most runs while 36 of 67 grind to step 300, so interventions systematically never reach the runs that need them, and the late stratum H3 needs is never populated.

Second, cheap and now possible: the capped fraction is 42% / 52% / 54% across sets 3 / 1 / 2. With all 200 tasks collected, that can be checked against task metadata to see whether it tracks anything real or is partition noise at n≈67.
