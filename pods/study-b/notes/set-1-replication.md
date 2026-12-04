# Study B, set 1: independent re-run

**This is a replication, not a new third of the dataset.** Set 1 had already been collected and merged to `main` (`results/study-b/set-1/`, 67/67). This run repeated the identical notebook on the identical 67 tasks, writing rows to `results/replications/study-b-set-1/` instead. `scripts/pool_collections.py` reads only `results/<study>/set-<n>/`, so none of these rows can be pooled or double-counted. Notebook: `pods/study-b/collection/collect_set_1_replication.ipynb` (the canonical run's executed notebook is untouched).

`scripts/validate_set.py` passes with 0 failures and 0 warnings. Among the 834 genuine coin flips (excluding `rand_prob = 1.0` post-cap rows), the intervention rate was 13.55% against the design's 15% (z = −1.17). The only `rand_prob` values are 0.075 / 0.85 / 1.0, and interventions landed at 29 distinct steps.

## Success rate

35 of 67 won, **52.2% ±12.0 points** (40.3–64.2%), inside the 40–70% window. The canonical run got 47.8% on the same tasks. 32 runs hit the 300-step cap and every one of them lost; no run failed early. Wins had a median of 69 steps, and 95% finished by step 258. The invalid-proposal rate was 9.2% (worst task 23.2%, best 0%) and flat across the run, between 7.7% and 11.3% in every 50-step window. Mean `tokens_in` was flat at 613–624 per step (`max_history=8`). Cost was **$0.427** (8.05M in / 0.31M out tokens, so output is 3.7% of tokens).

## What the replication shows

- **Outcomes are not stable per task.** The same 67 tasks under the same code and seeding came out differently on **19 of 67 (28%)**: 11 the replication won and the canonical run lost, and 8 the other way. The aggregate rates agree within noise (52% vs 48%), but a single run of a task is a noisy label. The likeliest cause is model sampling noise, and since the harness uses the same RNG for random substitutions it would also shift intervention timing — the replication's last intervention was at step 204, against the canonical run's 114. This matters for the supervisor: a per-task "this one is rescuable" target carries roughly this much label noise before any treatment effect.
- **The length bias in the untreated group reproduces.** All 8 never-treated runs won, with a median of 18 steps. The 59 treated runs won at about 46%. As the canonical run's note says, this is an artifact of who survives long enough to be sampled, not a treatment effect. Ever-fired T1 runs won 40.5% (n=42) and ever-fired T2 runs won 41.2% (n=51); the canonical run had 46.5% / 34.7%, so the T1-vs-T2 ordering flips between runs, which is more evidence that this descriptive split means nothing.
- **The intervention cap still runs out early.** 54 of 59 treated runs used both interventions, and 89 of 113 treated rows are at step ≤ 40. The late cell is thin (24 rows above step 40), though less empty than in the canonical run.
- **Stalls are loops of valid commands.** `task_2037` proposed `look` 212 times, `task_2038` and `task_2020` proposed `examine chest` 193 and 178 times, and `task_2019` proposed `look` 158 times. Every one is a legal command, so `proposed_valid` misses them. The Q4 stall (highest rejection rate) was `task_2048`, which proposed `open lavender scented chest` 17 times; the place to intervene is step 33.

## What is wrong with this data

1. **The run was interrupted.** The laptop slept at task 18, and the hung kernel was killed and restarted. Resume worked as designed: 67 distinct tasks, no orphaned trace rows, and the interrupted task was re-run from scratch. But the notebook's saved Part 5 output reads "17 already done | 50 to go" rather than one pass over all 67.
2. **It duplicates set 1.** It is useful only as a replication or noise estimate. Do not pool it with `results/study-b/set-1/`.
3. **24 rows have `proposed_action = None`** (the unparseable-reply tier, 0.18%). `proposed_valid` is correctly False on all of them.

## What to check with more budget

Run each task 3–5 times to measure the per-task outcome variance properly. If roughly a quarter of tasks flip between runs, the supervisor's labels and the power calculation both need to account for it. That is cheap: about $0.43 per 67-task pass.
