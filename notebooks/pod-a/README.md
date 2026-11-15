# Pod A notebooks — Study A (branching)

**Pod A owns Study A.** Three members; see `guide/studies/study-a.md` for the design.

Simulation and checking notebooks for Pod A. These are **not** the study itself — the study code
lives in `src/si/studies/study_a.py` and runs through `make run`. These notebooks are where you
work out the numbers that go into the design doc, and where you check that a function behaves
the way you think it does.

Everything here runs on your laptop with the random agent. No GPU, no model, no API key.

## What Study A is

```
baseline run ──► pick 2 branch points (one early, one late)
             ──► restore the exact state at each point
             ──► run T0 continue / T1 reflect / T2 roll back from there
             ──► compare outcomes across arms, holding the starting state fixed
```

Study A's whole validity rests on the restored state being *identical* across arms. Intro
notebook 02 confirmed that: replay was exact at prefix lengths 3, 5, 10 and 20 across three
games, on text, score, step count and the admissible-command set. That mechanism works.

Target scale is **200 tasks × 2 branch points × 3 arms ≈ 1,200 continuations**, plus a
ground-truth subset of 40 states × 3 arms × 5 seeds = 600. The authoritative numbers live in
`configs/study/study_a.yaml` and `configs/study/ground_truth.yaml` — that is the one place
scale is set, so check there rather than trusting a figure in prose.

(The original proposal said 500 tasks. It was cut to fit a club-project budget; the design is
unchanged, only the sample size.)

## Before you start

**Run [`../shared/P2_calibration.ipynb`](../shared/P2_calibration.ipynb) first**, or at least
read its result. It fixes the step budget, and A9's arithmetic depends on it.

The budget is **`medium` @ 300 steps**, not intro week's `easy` @ 30. Intro week's budget
produced a 0.0 win rate on every episode, which makes every treatment effect exactly zero by
construction. See [`guide/studies/calibration.md`](../../guide/studies/calibration.md).

## Where your work actually is

**Your collection notebook is not here.** It is in your pod folder:

```
pods/study-a/collection/collect_set_<your set>.ipynb
```

That is the one you run. It covers everything: environment check, your task partition, a live
run, the schema, the branch-point analysis that used to be A9, the collection itself, and your
own analysis at the end. See [`pods/study-a/README.md`](../../pods/study-a/README.md) for which
set is yours.

## What is in this folder

| Notebook | Status | What it is |
|---|---|---|
| [`A9_branch_points.ipynb`](A9_branch_points.ipynb) | **superseded** | A longer treatment of where branch points land. Its core is now Part 3b of every collection notebook, so all three of you do it and compare. Read this one if you want more depth; nothing depends on running it. |

A9 moved because a pod-wide notebook means one person does extra work while the other two wait.
Everything members are asked to run is divided evenly, three ways.

## House rules

- **Restart & Run All before committing.** The outputs are part of the deliverable, so they have
  to come from one clean top-to-bottom pass.
- **If a notebook looks wrong after you open it, do not save it.** Jupyter sometimes writes back
  a stale autosave. Run `git checkout -- notebooks/pod-a/<file>.ipynb` and reopen.
- **Numbers you produce here get copied into the design doc** (`guide/studies/study-a.md`). The
  notebook is the working; the doc is the record.
- Branch as `study-a/<your-name>/<desc>`, one task per branch.

## Where Pod A's other work lives

| Where | What |
|---|---|
| `pods/study-a/experiments/` | Experiment scripts (`make new-exp TEAM=study-a ...`) |
| `pods/study-a/notes/` | Your working notes |
| `guide/studies/study-a.md` | The design doc you write (task A6) |
| `src/si/studies/study_a.py` | The study code you implement |
