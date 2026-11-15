# The collection phase — read this first

One document for both pods. The per-set guides and the notebooks tell you what to *do*; this
tells you what you are part of and why it is built this way.

---

## 1. What the project is asking

When an AI agent is working through a task and starts going wrong, a supervisor could step in —
tell it to reconsider, or rewind it a few steps. The question is **when that actually helps**.

It is not the same as asking which runs are likely to fail. A run can be doomed and unrescuable,
or struggling but one nudge from recovering. Predicting failure tells you the first thing;
this project is after the second.

So the output is not a number. It is:

1. **A dataset** — agent runs with interventions applied at known, recorded probabilities
2. **A model trained on it** — the *supervisor*, which looks at an agent mid-run and decides
   whether stepping in is worth it

You are collecting (1). That is why the rows matter more than any single result.

---

## 2. The environment: TextWorld

Text adventure games. The agent reads a room description, picks a command, sees what happens.

```
-= Kitchen =-
You see a fridge, a counter, and a locked chest.

> open fridge
The fridge is empty.
```

Each task is generated from a seed, so it is identical on every machine and replayable exactly.
That exactness is what makes Study A possible at all.

**200 tasks** at the `medium` difficulty tier, 300 steps each. Both studies draw from the same
200 — deliberately, so the two designs can be compared without wondering whether one got easier
problems.

ALFWorld appears in the code as a fallback. Nobody needs it; do not download it.

---

## 3. The agent: ReAct

**You do not write this.** It is built, tested and working — you import it.

ReAct means the model writes a thought, then an action, at every step:

```
Thought: I need to find the key before I can open the chest.
Action: examine counter
```

`si.agent.react.ReactAgent` runs that loop. Worth knowing:

| Thing | Where | Why you might care |
|---|---|---|
| The loop itself | `src/si/agent/react.py` | Part 2 of your notebook shows it running live |
| The prompts | `src/si/agent/prompts.py` | `REFLECT_MESSAGE` **is** the T1 intervention |
| The interventions | `src/si/agent/executor.py` | T0/T1/T2, shared by both studies |
| Why those are frozen | `src/si/agent/README.md` | they are experimental design, not implementation |

**A real behaviour you will see.** On 9–27% of steps the model proposes a command the game no
longer accepts — `open coffer` when the coffer is already open — over and over. That is not a
bug. The replies are well formed 94.9% of the time; the agent is *stuck*. That is the exact
phenomenon this project studies, and Q4 in your notebook asks you to go find one.

When it happens the harness substitutes a random valid command, so the step after a substitution
is not the agent's own choice. Worth remembering when you read your own numbers.

---

## 4. The two studies

Both ask whether intervening helps. They differ in how they get a clean answer.

### Study A — branching (Pod A)

Play a task to some step, then **fork it three ways** from that identical state:

```
        ┌─ T0 continue, untouched
run ────┼─ T1 reflect prompt
        └─ T2 roll back a few steps
```

All three start from the same past, so any difference in how they end was caused by the
intervention. Two branch points per task, one early and one late.

200 tasks × 2 points × 3 arms = **1,200 continuations**.

This works because TextWorld replay is *exact* — re-applying the same actions gives a
byte-identical state. That was verified before any of this was designed.

### Study B — micro-randomized (Pod B)

Play each task once, straight through. Every few steps, roll a die: with probability `p`,
intervene; otherwise carry on. One run yields many small comparisons instead of one big one.

250 runs, roughly 500 interventions.

**`rand_prob` is the whole study.** It records the probability each arm was drawn with. Without
it you can only say interventions *correlate* with outcomes; with it you can say whether they
*caused* them. Nothing errors if it is wrong — it just quietly makes every estimate meaningless.

### Why both

Study A gives clean causal contrasts but costs 3× per task. Study B is cheap and gives many
decision points but needs the randomization to be exactly right. Each is a check on the other.

---

## 5. How the work divides

Six people, two pods of three, one third of a study each.

| Pod A → Study A | Pod B → Study B |
|---|---|
| set 1 — tasks 2000–2066 | set 1 — tasks 2000–2066 |
| set 2 — tasks 2067–2133 | set 2 — tasks 2067–2133 |
| set 3 — tasks 2134–2199 | set 3 — tasks 2134–2199 |

**Everyone in a pod runs identical code.** The only difference is which tasks. Your notebook
computes your partition — you never type a task id.

Two rules behind this:

- **Split by task, never by arm.** All three arms of a task stay with one person. If one member
  ran T0 and another ran T1, any difference between their laptops would contaminate the
  comparison that is the entire point.
- **The split is computed, not assigned.** A duplicated task double-counts in every estimate; a
  missed one shrinks the dataset. Neither raises an error, so `si.data.partition` guarantees the
  three sets are disjoint and complete — and Part 1 of your notebook makes you check it.

---

## 6. Where results go

**Into the repo, and then into `main` through your pull request.**

```
results/study-a/set-2/
  trace.jsonl      one line per agent step
  outcomes.jsonl   one line per finished run
```

Both follow `src/si/data/schema.py`, which is what lets six people's files concatenate.

The flow:

```
your branch → collect → commit → pull request → main
                                                 ↑
                                     six of these = the dataset
```

Nothing to upload. No artifact to chase. When all six branches merge, `main` holds every task
result for both studies.

**Collection is resumable.** Rows append one task at a time and flush. Close your laptop at task
30 of 67, come back tomorrow, re-run the cell — it skips what is done. A task counts as finished
only when its *outcome* row lands, so an interruption mid-task re-runs that task cleanly rather
than leaving half a trajectory in the dataset.

### Why the schema has these columns

The end goal is the supervisor: a model that sees a run mid-flight and decides whether to step
in. To train one you need, for each moment: what it looked like, what was done, and how it
turned out.

| Role | Columns |
|---|---|
| What it saw | `step`, `observation`, `action`, `valid_action`, `subgoal_progress` |
| What was done | `arm`, `rand_prob`, `decision_point` |
| How it turned out | `success`, joined from `outcomes.jsonl` on `run_id` |
| Bookkeeping | `task_id`, `run_id`, `branch_id`, `seed`, `study` |
| Cost | `tokens_in`, `tokens_out` |

---

## 7. The model, and the key

**`mistralai/Mistral-Small-24B-Instruct-2501`**, served by DeepInfra, billed per token.

One account, one key, shared by all six of you. It is in the pod channel — ask the lead. Put it
in `.env` locally, or in Colab's Secrets panel.

A shared key is fine here and simpler than six: everyone runs under identical conditions by
construction, so the six sets are poolable. It handles everyone collecting at once.

**Why per-token and not a rented GPU:** a GPU bills by the hour whether or not you are using it.
Per-token billing charges for work done. The whole project is estimated at about **$24 worst
case** — a provider cap stops it going further. Development and testing so far: $0.23.

**Cost per task is under a cent.** Do not worry about running something twice.

### Calibration

Difficulty was tuned before any of this: the agent succeeds **58%** of the time at `medium@300`,
inside the 40–70% window the design needs.

That window is not arbitrary. Below 40%, almost everything fails and an intervention has nothing
to rescue. Above 70%, almost everything succeeds and there is nothing to fix. Either way the
effect is near zero *by construction* and no amount of data helps.

If your own set comes out far outside 40–70%, say so before the pod pools anything.

---

## 8. Weights & Biases

Where you watch your collection run: tasks done, success rate, cost, live, from any browser.

```
project  si-collection
 └ group study-a / study-b
    └ run study-a-maya-collection-set-2
```

Open `si-collection`, group by **Group**, and the two studies separate into two blocks of three.

**It is a window, not the dataset.** Your rows are written to disk regardless. If W&B is down,
you still collect valid data — the notebook carries on and says so.

---

## 9. What you actually do

1. Set up — install, keys, `make data`, make your branch (your guide has the commands)
2. Open your notebook: `pods/<your study>/collection/collect_set_<n>.ipynb`
3. Work top to bottom. There are `TODO` cells you fill in and checks that tell you if it is
   wrong — same as the intro notebooks
4. Collect your set, across as many sittings as you like
5. Answer the analysis questions on your own data
6. Write a short note, open a pull request

Parts 1–4 of the notebook take about twenty minutes. Part 5 is the long one. Part 6 is the
interesting one.

**Runs on Colab too**, with the same "set runtime → Run all" protocol as the intro notebooks —
keys go in the Secrets panel instead of `.env`.

---

## 10. What is still open

Being straight about what is not finished, so nobody is surprised:

- **Your pod's study code is not written.** A7/A8 (branching) and B7/B8 (randomization) raise
  `NotImplementedError` with your task id. The 70 `xfail` tests are their specification — your
  task is done when its xfails pass. Until then the notebook collects **baseline** trajectories,
  which is real data and worth having.
- **Nobody is assigned to a set yet.** Both pod READMEs have an Owner column. Fill it in at the
  first meeting.
- **The preregistration is unwritten.** The decisions are all made and measured; recording them
  is the lead's job.

---

## 11. Where to look

| Question | File |
|---|---|
| What do I run? | `pods/<study>/collection/collect_set_<n>.ipynb` |
| Step-by-step for my set | `guide/collection/<study>-set-<n>.md` |
| Which set is mine? | `pods/<study>/README.md` |
| How is my study designed? | `guide/studies/<study>.md` |
| What is in a row? | `src/si/data/schema.py` |
| How does the agent work? | `src/si/agent/README.md` |
| Setup trouble | `guide/member-setup-guide.md` |
| Where results live | `results/README.md` |

Anything else: the pod channel. If something looks wrong, say so early — a half-collected set is
easy to resume, a fully-collected broken one has to be thrown away.
