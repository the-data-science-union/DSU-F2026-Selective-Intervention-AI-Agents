# Pod A notebooks — Study A (branching)

**Pod A owns Study A.** Three members; see `guide/studies/study-a.md` for the design.

Simulation and checking notebooks for Pod A. These are **not** the study itself — the study code
lives in `src/si/studies/study_a.py` and runs through `make run`. These notebooks are where you
work out the numbers that go into the design doc, and where you check that a function behaves
the way you think it does.

Everything here runs on your laptop with the random agent. No GPU, no model, no API key.

## What Study A is

```
task ──► baseline run (checkpoint every step)
          └─ 2 random branch points (one early, one late)
              └─ restore exact state → T0 continue, T1 reflect, T2 roll back
```

Because replay restores a state exactly, the three arms start from a byte-identical position.
That is what makes the comparison causal: the only thing that differs between the arms is the
intervention. Target scale is ~500 tasks × 2 branch points × 3 arms ≈ 3,000 continuations, plus
a ground-truth subset of ~70 states run under every arm with 8 seeds.

## Notebooks

| Notebook | Task | What it answers |
|---|---|---|
| `A9_branch_points.ipynb` | A9 | Over run lengths 10–100, where do branch points land? Are the early and late halves balanced? Is there a run length where the rule degenerates? |

Add a notebook here when a task asks for one. Name it `<task-id>_<slug>.ipynb` so it is obvious
which issue it belongs to.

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
