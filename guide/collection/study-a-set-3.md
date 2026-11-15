# Study A — branching — set 3: your guide

You are one of three people collecting data for Study A. The three
of you run the **identical code**; the only difference is which tasks you were handed. You have
set 3, the others have sets 1 and 2.

Everything you need is in one notebook:

```
notebooks/pod-a/collect_set_3.ipynb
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

You play a task until a chosen moment, then fork the run into three copies: one continues untouched (T0), one gets a reflect prompt (T1), one is rolled back a few steps (T2). All three start from the identical state.

That identical starting state is the whole design. Any difference in how the three end is caused by the intervention, because nothing else differs.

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
outputs/collections/study-a-set-3/
  trace.jsonl      one line per agent step
  outcomes.jsonl   one line per finished run
```

Those two files are your deliverable. Do not delete them, and do not edit them by hand.

## Watch for

- **Every arm succeeding, or every arm failing.** Then the task is too easy or too hard and the comparison carries no information. Say so before finishing the set.
- **The three arms behaving identically.** They start from the same state, so the first few steps often match -- but if whole runs are identical, the intervention is not being applied.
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
pods/study-a/notes/<yourname>-set-3.md
```

Three or four paragraphs. The most valuable thing you can write is anything that looked wrong,
because you are the only person who watched these runs happen.

## Reference

| What | Where |
|---|---|
| Your notebook | `notebooks/pod-a/collect_set_3.ipynb` |
| The study design | `guide/studies/study-a.md` |
| Row format | `src/si/data/schema.py` |
| Your pod's workspace | `pods/study-a/` |
| Setup help | `guide/member-setup-guide.md` |

Pod A channel for anything else.
