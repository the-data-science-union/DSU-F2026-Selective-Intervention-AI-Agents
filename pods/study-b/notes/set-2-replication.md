# Study B, set 2: collection note

**This is a replication of set 2, not the canonical set.** The canonical run collected set 2 the same night, and that run is the one in `results/study-b/set-2/`. The replication is in `results/replications/study-b-set-2/`, with the notebook at `pods/study-b/collection/collect_set_2_replication.ipynb`. It's kept out of `results/study-b/` so the same 67 tasks aren't pooled twice. The two runs agree closely: both won 31/67 (46.3%), both had 36 runs hit the cap, and the invalid-action rates were 9.0% vs 8.7%. They're still independent runs, though: only 29 of the 67 tasks ended with the same result and step count.

Set 2 won 31 of 67 tasks, **46.3% ± 11.9 points** (34–58%). That's inside the 40–70% window, a bit below the pilot's 58% and the canonical run's 57.6% on set 3, but well within the noise for 67 tasks. All 67 are `medium` (`task_2067`–`task_2133`), with no duplicates, and trace and outcomes agree (67 runs in each).

The randomization looks clean. Across the 784 decision points where a coin was actually flipped (`rand_prob < 1.0`), the intervention rate was **15.18% against the designed 15%** (z = +0.14). The arms split 84.8% / 7.1% (T1) / 8.0% (T2). Every treated row carries `rand_prob = 0.075`, and no non-decision row carries a probability at all.

The model proposed a command the game would not accept on **9.0%** of steps, close to the canonical run's 9.6% and set 1's 9.5%.

## Results

- **Every failure hit the cap.** All 36 losses ran to step 300; none ended early. Median `steps_used` across the set is 300. Wins are usually quick (median 41 steps), but the tail is long: 90% of wins were done by step ~192 and the slowest took 273. A reasonable give-up point is around **step 200**.
- **Invalid proposals don't grow over a run.** The rate sits between 7% and 11% in every 20-step bucket from 0 to 300. It varies more by task, from 0% to 33% (`task_2067`), median 8%.
- **Cost: $0.44 for the set**, about $0.0066 per task, from 8.28M input and 0.32M output tokens. Output is 3.7% of tokens. Prompt size is flat at about 600–630 input tokens per step after step 1, so raising the step cap would scale cost linearly.

## What was surprising

- **The cap, not the coin, limits treatment.** 55 of 67 runs used both interventions, 9 got one, and 3 got none. 3,604 decision rows carry `rand_prob = 1.0` because the cap had been reached, against 784 real coin flips. Interventions landed at 28 distinct steps, mostly before step 60, and the latest in the whole set was step 165. The failures all ran on to 300, so the late part of a stuck run, where intervening might matter most, is almost never randomized. Same pattern seen in the canonical run.
- **The untreated runs are not a control group.** The 3 never-treated runs (`task_2067`, `2073`, `2077`) all won, in 36, 31 and 3 steps. They escaped treatment only by finishing early. Runs where T1 fired won 36% (n=45) and runs where T2 fired won 42% (n=50), but those figures are length-biased and are not an estimate of anything.
- **The worst "invalid" stall fixed itself.** `task_2067` had the highest invalid rate (33%). It asked for `go west` 13 times, including three refused in a row at steps 9–11, and then won at step 36. A supervisor stepping in at step 12 would have spent money on a run that didn't need it.
- **The real stalls are valid-command loops.** `task_2103` ran `look` 179 times, `task_2095` ran `examine Canadian locker` 147 times, `task_2117` ran `examine type 7 safe` 136 times, and `task_2093` ran `go north` 134 times. These are all legal commands, so `proposed_valid` doesn't flag them. A stall detector needs repetition plus no score change.

## What is wrong with the data (or nearly was)

1. **The first attempt collected the wrong tasks.** The machine only had the 20 intro-week medium tasks, so the partition split those three ways and yielded 7 tasks (`task_2000`–`2019` range) instead of 67. Two of them (`task_2007`, `task_2008`) were collected before this was noticed, and were removed from both files before committing (backup kept locally). After `make data` generated all 200 tasks, the partition came out as `task_2067`–`task_2133`, matching the canonical run's set 3 starting at `task_2134`. **The partition depends on how many tasks exist locally and nothing warns about it.** Asserting `len(all_tasks) == 200` in Part 1 of every collection notebook would catch it.
2. **An old `.env` silently overrides the shared endpoint.** My intro-week `.env` still pointed `LLM_BASE_URL` at `localhost:8000` with the Qwen model, and `load_dotenv()` wins over the notebook's shared defaults. It failed loudly here (connection refused), but if someone had a working local server it would have collected on the wrong model. Worth an assert on `LLM_MODEL` in the setup cell.
3. **24 rows have `proposed_action = None`**, the unparseable-reply tier, which the canonical run also saw. `proposed_valid` is `False` on those rows. They're missing actions, not invalid ones.
4. **Q4's check cell counts the wrong column.** It counts `rows["action"] == repeated_action`, but the TODO asks for the repeated *proposed* action, and `action` is the substitute that actually ran. It happened to pass here because `go west` also ran 6 times, but it can fail on a genuine stall.
5. **`make install` fails on Intel Macs.** `econml` → `numba` → `llvmlite 0.50.0` has no x86_64 macOS wheel and won't build. Collection doesn't need it, but the analysis might.

## What to check with more budget

Move the decision points later, or make them adaptive. Triggering on the same command repeated with no score change would catch the `look` × 179 loop. The current every-3-steps rule spends its whole budget in the first ~60 steps, while all 36 failures were still running at step 300.
