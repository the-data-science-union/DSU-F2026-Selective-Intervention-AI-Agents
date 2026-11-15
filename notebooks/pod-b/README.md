# Pod B notebooks — Study B (micro-randomized)

**Pod B owns Study B.** Three members; see `guide/studies/study-b.md` for the design.

Simulation and checking notebooks for Pod B. These are **not** the study itself — the study code
lives in `src/si/studies/study_b.py` and runs through `make run`. These notebooks are where you
work out the numbers that go into the design doc, and where you check that a function behaves
the way you think it does.

Everything here runs on your laptop with the random agent. No GPU, no model, no API key.

## Before you start

**Run [`../shared/P2_calibration.ipynb`](../shared/P2_calibration.ipynb) first**, or at least
read its result. It fixes the step budget, and B9's power arithmetic depends on it directly.

The budget is **`medium` @ 300 steps**, not intro week's `easy` @ 30. That matters a lot here: a
300-step run has roughly ten times the decision points of a 30-step run, which changes Study B's
power arithmetic substantially and in your favour. See
[`guide/studies/calibration.md`](../../guide/studies/calibration.md).

## What Study B is

```
full run ──► every 3 steps (after step 3):
               with probability 0.15 intervene (T1 reflect or T2 roll back, chosen at random),
               otherwise continue
             at most 2 interventions per run
         ──► log success, tokens, and the randomization probability at every decision point
```

Study B never rewinds. It randomizes *within* a single run as it goes. The analysis is only
causal because every decision point records **the probability the arm was drawn with**
(`rand_prob` in the trace schema). If that probability is wrong or missing, the data cannot be
analysed — so it is the thing to be most careful about. Target scale is ~600 full runs, on tasks
separate from Study A's.

## Notebooks

**Your collection notebook is not here.** It is in your pod folder:

```
pods/study-b/collection/collect_set_<your set>.ipynb
```

That is the one you run. It covers everything: environment check, your task partition, a live
run, the schema, the decision-point analysis that used to be B9, the collection itself, and your
own analysis at the end. See [`pods/study-b/README.md`](../../pods/study-b/README.md) for which
set is yours.

| Notebook | Status | What it is |
|---|---|---|
| [`B9_decision_points.ipynb`](B9_decision_points.ipynb) | **superseded** | A longer treatment of decision-point counts and the choice of `p`. Its core is now Part 3b of every collection notebook, so all three of you do it and compare. Read this one if you want more depth; nothing depends on running it. |

B9 moved because a pod-wide notebook means one person does extra work while the other two wait.
Everything members are asked to run is divided evenly, three ways.

Pod B also owns **task S4, the stall detector** (`src/si/studies/stalls.py`), which both studies
depend on. Intro notebook 03 showed the score-only rule fires on 93% of moves and is therefore
useless for selecting moments. See
[`guide/studies/stall-detection.md`](../../guide/studies/stall-detection.md).

## House rules

- **Restart & Run All before committing.** The outputs are part of the deliverable, so they have
  to come from one clean top-to-bottom pass.
- **If a notebook looks wrong after you open it, do not save it.** Jupyter sometimes writes back
  a stale autosave. Run `git checkout -- notebooks/pod-b/<file>.ipynb` and reopen.
- **Numbers you produce here get copied into the design doc** (`guide/studies/study-b.md`). The
  notebook is the working; the doc is the record.
- Branch as `study-b/<your-name>/<desc>`, one task per branch.

## Where Pod B's other work lives

| Where | What |
|---|---|
| `pods/study-b/experiments/` | Experiment scripts (`make new-exp TEAM=study-b ...`) |
| `pods/study-b/notes/` | Your working notes |
| `guide/studies/study-b.md` | The design doc you write (task B6) |
| `src/si/studies/study_b.py` | The study code you implement |
