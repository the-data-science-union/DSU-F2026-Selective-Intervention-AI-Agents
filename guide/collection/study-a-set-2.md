# Study A — branching — set 2: your guide

You are one of three people collecting data for Study A. The three
of you run the **identical code**; the only difference is which tasks you were handed. You have
set 2, the others have sets 1 and 3.

Everything you need is in one notebook:

```
pods/study-a/collection/collect_set_2.ipynb
```

## Before you start

Four steps, about ten minutes. Do them in order.

**1. Install the project.**

```bash
make install
```

**2. Put the keys in place.** Running the agent calls a model over the internet, which costs
money and needs a key. The lead has one account and everyone shares it. The keys are not in the
repo, because secrets never go into git — so you add them by hand, once.

Ask the lead for these four values (they are in the pod channel), then:

```bash
cp .env.example .env
open -e .env          # or: nano .env
```

Paste the values in, and set `LLM_MODE=record`:

```
LLM_BASE_URL=...
LLM_API_KEY=...
LLM_MODEL=...
LLM_MODE=record
WANDB_API_KEY=...
```

`record` means every reply gets saved locally, so re-running a task you have already run costs
nothing.

**3. Check it works.**

```bash
make check-llm
```

Five checks should pass, ending with `All checks passed`. If any fail, stop and ask in the pod
channel — nothing below works without this.

**4. Generate the tasks.**

```bash
make data
```

Takes a few seconds and skips anything already there, so running it twice is harmless.

**5. Make your own branch.** A branch is your own copy of the project to work in, so your
changes cannot overwrite a podmate's. Replace `yourname` with your first name:

```bash
git checkout -b study-a/yourname/set-2
```

Check it worked with `git branch --show-current`. It should print your branch, not `main`.

**6. Claim the set.** Open the notebook and run its very first cell, with your first name in
it. It will not let you past the placeholder. Then tell your pod which set you took — if two
people take the same one, the dataset ends up a third short and nobody finds out until the end.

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

Study A set 2 and Study B set 2 are the **same task ids**. That is
deliberate: the two studies then differ only in design, so they can be compared at the end.

## You can stop whenever you like

Part 5 is the long one — expect roughly 11 hours across the whole set. It is built to be
interrupted.

Rows are written to disk one task at a time. A task counts as done only when its outcome row
lands, so a task interrupted halfway is re-run from the start rather than left as half a
trajectory in the dataset.

To resume: open the notebook, run the setup cells, run the collection cell again. It skips what
you already did.

```
outputs/collections/study-a-set-2/
  trace.jsonl      one line per agent step
  outcomes.jsonl   one line per finished run
```

Those two files are your deliverable. Do not delete them, and do not edit them by hand.

## What normal looks like

Measured on the real endpoint, November 2026, so you can tell normal from broken:

| | Expect |
|---|---|
| Success rate | **40-70%**, around 58% on the calibration run |
| Steps per task | ~39 median when it wins (long tail to ~290); the 300 cap when it does not |
| Invalid-action rate | **9-27%**, varying a lot by task |
| Cost per task | about 3 cents (7 continuations) |
| Cost for your whole set | about $2.20 |
| Time per task | about 10 minutes (measured) |

The invalid-action rate looks alarming and is not. The replies are well formed; the model keeps
proposing a command the environment no longer accepts -- `open coffer` when the coffer is
already open. That is a genuine stall, which is the thing this project studies. Q4 in the
notebook asks you to go and find one.

What would be abnormal: a success rate near 0% or near 100%, or an invalid rate above ~40%.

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

Part 6 of the notebook is your own analysis -- success rate, run lengths, invalid actions, what
it cost. Work through it; the questions are real ones, not busywork.

Then write a short note in `pods/study-a/notes/yourname-set-2.md` -- three or four
paragraphs. The most valuable thing you can write is anything that looked wrong, because you
are the only person who watched these runs happen.

Then open a pull request. Replace `yourname` with your first name:

```bash
git add results/study-a/set-2/
git add pods/study-a/collection/collect_set_2.ipynb
git add pods/study-a/notes/yourname-set-2.md
git commit -m "study-a: collect set 2"
git push -u origin study-a/yourname/set-2
```

Then open the repo on GitHub and click **Compare & pull request**, and ask one podmate to
review. Restart & Run All before you commit, so the notebook's outputs come from one clean pass.

**Your rows are in the pull request too.** They live in `results/study-a/set-2/`,
inside the repo, so they travel with your branch. When all six branches have merged, `main`
holds the complete dataset for both studies -- nobody assembles it by hand.

## Reference

| What | Where |
|---|---|
| Your notebook | `pods/study-a/collection/collect_set_2.ipynb` |
| The study design | `guide/studies/study-a.md` |
| Row format | `src/si/data/schema.py` |
| Your pod's workspace | `pods/study-a/` |
| Setup help | `guide/member-setup-guide.md` |

Pod A channel for anything else.
