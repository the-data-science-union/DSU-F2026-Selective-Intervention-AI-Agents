# Notebooks

| Folder | Who | What |
|---|---|---|
| [`intro/`](intro/) | everyone, week 1 | The five intro explorations. **Done** — all five merged. |
| [`shared/`](shared/) | both pods | Work both studies depend on, starting with the calibration gate. |
| [`pod-a/`](pod-a/) | Pod A | Study A (branching) |
| [`pod-b/`](pod-b/) | Pod B | Study B (micro-randomized) |

**Pod A owns Study A. Pod B owns Study B.** The folder names say the pod; the study each pod
owns is in that folder's README.

## What intro week established

All five notebooks are merged. The findings that changed the plan:

| Notebook | Finding | Consequence |
|---|---|---|
| 01 (Ved) | Replay exact; random agent win rate **0.0** at `easy @ 30`, every episode cut off at the cap | the step budget had to change — see `shared/` |
| 02 (Sahil) | Replay exact at prefix lengths 3/5/10/20 across 3 games | Study A's checkpoint mechanism is sound |
| 03 (Shravani) | Score-only stall detector fires on **93%** of moves; score moved in **1 of 20** episodes | detection needs state signals, not score — task S4 |
| 04 (lead) | Trace schema reference run | the shape both studies write into |
| 05 (Mili) | Difference-in-means recovered the **wrong sign** on both arms; rigging assignment biased it further | randomization and `rand_prob` are load-bearing |

Notebook 05's result is worth reading carefully: the estimator returned −0.015 and −0.010 where
the truth was +0.009 and +0.010. With 6,000 rows and *correct* randomization, the error was
larger than the effect. That is a power problem, not a bug, and it is why both pods size their
studies before collecting.

## Order of work for Task Set 2

1. `shared/P2_calibration.ipynb` — the gate. Fixes the tier and step budget.
2. `pod-a/A9_branch_points.ipynb` and `pod-b/B9_decision_points.ipynb` — size each design
   against that budget.

Both pod notebooks run on a laptop with the random agent. No GPU, no model, no API key.

## House rules

- **Restart & Run All before committing.** The outputs are part of the deliverable.
- **If a notebook looks wrong after you open it, do not save it.** Jupyter can write back a
  stale autosave — it silently deleted exercises twice during intro week. Run
  `git checkout -- notebooks/<path>` and reopen.
- Name a new notebook `<task-id>_<slug>.ipynb` so it is obvious which issue it belongs to.
- Numbers you produce get copied into the design doc. The notebook is the working; the doc is
  the record.
