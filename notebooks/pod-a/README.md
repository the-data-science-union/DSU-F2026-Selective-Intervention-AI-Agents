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

Target scale is ~500 tasks × 2 branch points × 3 arms ≈ 3,000 continuations, plus a
ground-truth subset of ~70 states × 3 arms × 8 seeds ≈ 1,700.

## Before you start

**Run [`../shared/P2_calibration.ipynb`](../shared/P2_calibration.ipynb) first**, or at least
read its result. It fixes the step budget, and A9's arithmetic depends on it.

The budget is **`medium` @ 300 steps**, not intro week's `easy` @ 30. Intro week's budget
produced a 0.0 win rate on every episode, which makes every treatment effect exactly zero by
construction. See [`guide/studies/calibration.md`](../../guide/studies/calibration.md).

## Notebooks

| Notebook | Task | Status | What it answers |
|---|---|---|---|
| [`A9_branch_points.ipynb`](A9_branch_points.ipynb) | A9 | **ready to work in** | Where branch points land across run lengths, whether the early and late halves are cleanly separated, and the shortest run that can still supply two valid points. |

The notebook is already built: setup cells, the explanation of what the task is for, worked
examples, and five `TODO` cells where you write the analysis. Open it and work top to bottom.

It needs the pod's function implemented first (A7). Until then those cells raise
`NotImplementedError` naming the task — that is expected, not a broken notebook.

Add another notebook here when a later task asks for one. Name it `<task-id>_<slug>.ipynb` so it
is obvious which issue it belongs to.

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
