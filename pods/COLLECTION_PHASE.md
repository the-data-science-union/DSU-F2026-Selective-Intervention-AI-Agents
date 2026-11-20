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

### The three arms

Both studies use the same three, stored in the data as the integer in `arm`:

| `arm` | Name | What actually happens |
|---|---|---|
| `0` | `T0_CONTINUE` | Nothing. The control. |
| `1` | `T1_REFLECT` | One fixed message is inserted: restate the goal, assess recent progress, continue. Same wording every time — it **is** the treatment, so it is frozen. `si/agent/prompts.py:REFLECT_MESSAGE` |
| `2` | `T2_ROLLBACK` | The game is restored to **3 steps earlier** and the agent re-chooses from there. Its memory is truncated to match, or it would "remember" actions that no longer happened. |

(`arm 3`, restart, exists in the code but is not part of this phase.)

### Study A — branching (Pod A)

Play a task until a chosen step, then **fork it three ways from that exact state**:

```
                    ┌─ T0  continue untouched   ─→ win / lose
run ──── step 37 ───┼─ T1  reflect, then go on  ─→ win / lose
                    └─ T2  back to step 34      ─→ win / lose
```

All three futures share one past, so any difference in how they end was caused by the
intervention and nothing else. That is the cleanest causal comparison available.

The exact numbers, from `configs/study/study_a.yaml`:

| Setting | Value |
|---|---|
| `n_tasks` | 200 |
| `branch_points_per_task` | 2 — one in the first half, one in the second |
| `arms` | T0, T1, T2 |
| `seeds_per_branch` | 1 |

**200 × 2 × 3 = 1,200 continuations**, 400 per arm.

Why two branch points rather than one: H3 says interventions help more *after* the agent has
started struggling. One early and one late is the cheapest way to see whether timing matters.

This only works because TextWorld replay is **exact** — re-applying the same action prefix
gives a byte-identical state, verified at prefix depths 7, 27, 57, 87 and 117 before any of
this was designed. Without that, "the same past" would be a claim rather than a fact.

### Study B — micro-randomized (Pod B)

Play each task once, straight through. At regular points, roll a die.

```
step:   1  2  3* 4  5  6* 7  8  9* 10 11 12* ...
             ↓        ↓        ↓         ↓
          roll     roll     roll      roll        * = decision point
```

The exact numbers, from `configs/study/study_b.yaml`:

| Setting | Value | Meaning |
|---|---|---|
| `n_runs` | 250 | one run per task, no branching |
| `decision_every_n_steps` | 3 | a decision point every 3rd step — about 100 per 300-step run |
| `intervene_prob` | 0.15 | at each one, a 15% chance of intervening |
| `interventions` | T1, T2 | which arm, chosen at random when it fires |
| `max_interventions_per_run` | 2 | a cap, so one run cannot be all treatment |

Roughly **500 interventions** across the study. One run yields many small comparisons instead
of one big one, which is why it is far cheaper per unit of evidence than Study A.

**`rand_prob` is the whole study.** Every row records the probability its arm was drawn with
(0.15 here). Without it you can only say interventions *correlate* with outcomes. With it you
can say whether they *caused* them, because you know what would have happened by chance.

Nothing raises an error if it is missing or wrong. The analysis still runs and still produces
numbers. They are just not causal estimates any more, and nothing in the pipeline will tell
you. Of everything in this phase, this is the single thing most worth double-checking.

### Why run both

| | Study A | Study B |
|---|---|---|
| Comparison | three futures of one past | treated vs untreated decision points |
| Cost per task | 3× (one run per arm) | 1× |
| Evidence per task | 2 clean contrasts | ~100 decision points, ~2 treated |
| Fails if… | replay is not exact | `rand_prob` is wrong |

They fail in different ways, so agreeing answers are much stronger than either alone. That is
the point of doing both rather than picking one.

---

## 5. How the work divides

Six people, two pods of three, one third of a study each.

| Set | Tasks | How many | Same for both pods? |
|---|---|---|---|
| 1 | `medium/task_2000` … `medium/task_2066` | 67 | yes |
| 2 | `medium/task_2067` … `medium/task_2133` | 67 | yes |
| 3 | `medium/task_2134` … `medium/task_2199` | 66 | yes |

So Study A set 2 and Study B set 2 are the **identical 67 task ids**. The two studies differ
only in what they do with them.

**Everyone in a pod runs identical code.** The only difference is which tasks. Your notebook
computes your partition from your set number — you never type a task id, and there is no list
to copy from anywhere.

What that costs you in time: 67 tasks, a few minutes each, so **a few hours** — spread over as
many sittings as you like. More on that in §6.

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
  trace.jsonl      one line per agent step     (~5,500 lines when you are done)
  outcomes.jsonl   one line per finished run   (67 lines, or 402 for Study A with arms)
```

Both follow `src/si/data/schema.py`, which is what lets six people's files concatenate.

One `trace.jsonl` line, abridged:

```json
{"task_id": "medium/task_2067", "run_id": "medium-task_2067-1a0f2680", "study": "study-a",
 "step": 37, "action": "unlock chest with key", "valid_action": true,
 "arm": 1, "rand_prob": null, "decision_point": false,
 "observation": "You unlock the chest.", "subgoal_progress": 3.0,
 "tokens_in": 812, "tokens_out": 27, "seed": 0, "branch_id": "b2"}
```

And one `outcomes.jsonl` line:

```json
{"run_id": "medium-task_2067-1a0f2680", "task_id": "medium/task_2067", "branch_id": "b2",
 "arm": 1, "seed": 0, "success": true, "steps_used": 54, "tokens_used": 24310}
```

`success` comes from the game itself — never from the model's opinion, never from anyone's
judgement. That is non-negotiable: the thing being studied cannot also be the thing scoring
the result.

The flow:

```
your branch → collect → commit → pull request → main
                                                 ↑
                                     six of these = the dataset
```

Nothing to upload. No artifact to chase. When all six branches merge, `main` holds every task
result for both studies.

**Collection is resumable, and you will need that.** 67 tasks at a few minutes each is a few
hours. Nobody sits through that in one go.

Rows append one task at a time and flush to disk immediately. Close your laptop at task 30,
come back tomorrow, re-run the same cell:

```
67 tasks in your set | 30 already done | 37 to go

  [31/67] medium/task_2097  WON   steps=42  (118s)
        so far: 61% success | $0.019 | ~74 min left
```

It picks up at 31. Nothing is re-run, nothing is re-paid for.

A task counts as finished only when its **outcome** row lands — which is written *after* its
trace rows. So a task interrupted halfway is re-run from the start next time, rather than
sitting in the dataset as half a trajectory that nothing downstream could detect.

Safe to do: stop mid-run, restart the kernel, run the cell twice, collect over four sittings.
Not safe: editing the `.jsonl` files by hand.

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

One account, one key, shared by all six of you — and it is **already in your collection
notebook's setup cell**, so there is nothing to ask for and nothing to paste. It is still a
project secret: do not post it anywhere outside the team.

A shared key is fine here and simpler than six: everyone runs under identical conditions by
construction, so the six sets are poolable. It handles everyone collecting at once.

**Why per-token and not a rented GPU:** a GPU bills by the hour whether or not anyone is using
it — leave one running over a weekend by accident and that is the project's budget gone.
Per-token billing charges only for work done, so an idle laptop costs nothing.

The arithmetic, at the published rate of $0.05 per million input tokens and $0.08 per million
output:

| | Cost |
|---|---|
| One task | under $0.01 |
| Your 67-task set | ~$0.30 |
| Both studies, worst case (every run burns all 300 steps) | **~$24** |
| Spent on building and testing all of this | $0.23 |

There is a spending cap on the account as a hard stop. **Do not worry about running something
twice** — a re-run costs less than a cent, and `LLM_MODE=record` caches every reply, so
re-running a task you have already done costs nothing at all.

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
    └ run study-a-<your name>-collection-set-2
```

Open `si-collection`, group by **Group**, and the two studies separate into two blocks of three.

**It is a window, not the dataset.** Your rows are written to disk regardless. If W&B is down,
you still collect valid data — the notebook carries on and says so.

---

## 9. What you actually do

Setup, once — about ten minutes:

```bash
make install                      # dependencies
cp .env.example .env              # then paste in the four values from the pod channel
make check-llm                    # five checks, all should pass
make data                         # generates the 200 tasks, takes seconds
git checkout -b study-a/yourname/set-2    # your own branch; use your study and set
```

Then open `pods/<your study>/collection/collect_set_<n>.ipynb` and work top to bottom:

| Part | What | Time |
|---|---|---|
| Setup | finds the repo, loads your keys, calls the model once | 2 min |
| 1 | your task partition — and you write the check that proves the sets do not overlap | 5 min |
| 2 | one task runs live, with the agent's thoughts printed beside its actions | 5 min |
| 3 | the row format, and you build one | 5 min |
| 3b | the design parameter your study depends on — all three of you check it and compare | 10 min |
| 4 | the store, and a resume check | 5 min |
| **5** | **collect your 67 tasks** | **a few hours, any number of sittings** |
| 6 | six analysis questions on your own data | 30–60 min |
| 7–8 | check what you are handing in, then commit and open a PR | 10 min |

Ten `TODO` cells you fill in, three checks that tell you plainly if something is wrong — same
shape as the intro notebooks.

**Colab works too.** Same "set runtime → Run all" protocol as the intro notebooks. The
difference: there is no `.env` on Colab, so the four keys plus `GH_TOKEN` go in the Secrets
panel (the key icon in the left sidebar), each with its toggle switched on.

---

## 10. What is still open

Being straight about what is not finished, so nobody is surprised:

**Your pod's study code is not written yet.** These four functions raise `NotImplementedError`
naming the task that owns them:

| Function | File | Task | What it does |
|---|---|---|---|
| `choose_branch_points` | `si/studies/study_a.py` | A7 | picks where to fork a run |
| `assign_arms` | `si/studies/study_a.py` | A8 | assigns T0/T1/T2 at a branch point |
| `is_decision_point` | `si/studies/study_b.py` | B7 | is this step one where the die is rolled? |
| `sample_intervention` | `si/studies/study_b.py` | B8 | returns **(arm, probability)** — the probability is `rand_prob` |

The 70 `xfail` tests in `tests/` are their specification: your task is done when its xfails
pass. `pytest tests/test_study_a.py` shows you exactly what is expected.

**Until those land, the notebook collects baseline trajectories** — real runs with no
interventions. That is useful data (it is the T0 arm, and it tells you the success rate on your
tasks), and it is also how you learn the loop before the study logic complicates it.

**Sets are claimed, not assigned.** The first cell of every notebook asks for your name and
refuses to go further without it. Run it, then tell your pod which set you took — two people on
set 1 and nobody on set 3 is the one mistake that costs a third of the dataset, and it does not
surface until the pod tries to pool at the end.

**The preregistration is unwritten.** Every decision it needs is made and measured; recording
them is the lead's job, not yours.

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
