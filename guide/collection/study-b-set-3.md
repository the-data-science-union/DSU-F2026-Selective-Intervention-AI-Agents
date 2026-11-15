# Study B — micro-randomized — set 3: your guide

You are one of three people collecting data for Study B. The three
of you run the **identical code**; the only difference is which tasks you were handed. You have
set 3, the others have sets 1 and 2.

Everything you need is in one notebook:

```
pods/study-b/collection/collect_set_3.ipynb
```

## Before you start

You need a `.env` with the model endpoint and your W&B key. The lead gives you these. Check it
works:

```bash
make check-llm
```

Five checks should pass, ending with `All checks passed`. If any fail, stop and ask — nothing
below works without it.

## What you are collecting, and why

You play each task once, straight through. Every few steps you roll a die: with probability `intervene_prob` the agent gets an intervention, otherwise it carries on. One run yields many small comparisons instead of one big one.

`rand_prob` -- the probability the arm was drawn with, recorded on every row -- is what makes this causal. Get it wrong and every estimate is invalid, with no error raised anywhere.

Your rows join the other five sets to form the benchmark dataset. A lightweight model is then
trained on it to predict *when* intervening is worth it. That is the project's actual output,
and your set is a sixth of it.

## Your tasks

The split is computed, not assigned. The notebook works it out and checks it:

- your set does not overlap the other two
- the three sets together cover every task

Both checks run in Part 1. If either fails, stop and tell the lead — a duplicated task
double-counts in the pooled dataset, and a missed one shrinks it, and neither raises an error
on its own.

Study A set 3 and Study B set 3 are the **same task ids**. That is
deliberate: the two studies then differ only in design, so they can be compared at the end.

## You can stop whenever you like

Part 5 is the long one — expect a few hours across the whole set. It is built to be
interrupted.

Rows are written to disk one task at a time. A task counts as done only when its outcome row
lands, so a task interrupted halfway is re-run from the start rather than left as half a
trajectory in the dataset.

To resume: open the notebook, run the setup cells, run the collection cell again. It skips what
you already did.

```
outputs/collections/study-b-set-3/
  trace.jsonl      one line per agent step
  outcomes.jsonl   one line per finished run
```

Those two files are your deliverable. Do not delete them, and do not edit them by hand.

## What normal looks like

Measured on the real endpoint, November 2026, so you can tell normal from broken:

| | Expect |
|---|---|
| Success rate | **40-70%**, around 58% on the calibration run |
| Steps per task | ~35 when it wins; the 300 cap when it does not |
| Invalid-action rate | **9-27%**, varying a lot by task |
| Cost per task | under a cent |
| Time per task | a few minutes |

The invalid-action rate looks alarming and is not. The replies are well formed; the model keeps
proposing a command the environment no longer accepts -- `open coffer` when the coffer is
already open. That is a genuine stall, which is the thing this project studies. Q4 in the
notebook asks you to go and find one.

What would be abnormal: a success rate near 0% or near 100%, or an invalid rate above ~40%.

## Watch for

- **No interventions firing at all.** Check `intervene_prob` and the decision-point spacing. A run with zero interventions contributes nothing.
- **`rand_prob` coming out as None or 0.** That column is the analysis. If it is missing, the data cannot be used, and nothing will tell you except this check.
- **Every task failing.** Stop after three or four and ask. Something is wrong with the setup,
  and running the full set would waste hours and money.
- **The same action repeating forever.** That is a stall, which is the thing the project
  studies — but if it happens on every task from step one, it is a bug, not a finding.

When something looks wrong, stop and ask in the pod channel. A half-collected set is easy to
resume; a fully-collected broken set has to be thrown away.

## When you finish

Part 6 of the notebook is your own analysis — success rate, run lengths, invalid actions, what
it cost. Work through it; the questions are real ones, not busywork.

Then write up what you found:

```
pods/study-b/notes/<yourname>-set-3.md
```

Three or four paragraphs. The most valuable thing you can write is anything that looked wrong,
because you are the only person who watched these runs happen.

## Reference

| What | Where |
|---|---|
| Your notebook | `pods/study-b/collection/collect_set_3.ipynb` |
| The study design | `guide/studies/study-b.md` |
| Row format | `src/si/data/schema.py` |
| Your pod's workspace | `pods/study-b/` |
| Setup help | `guide/member-setup-guide.md` |

Pod B channel for anything else.
