# Shared notebooks

Work that **both** pods depend on. Not owned by either pod alone, so changes here get a review
from someone in each.

| Notebook | Task | Owner | What it decides |
|---|---|---|---|
| [`P2_calibration.ipynb`](P2_calibration.ipynb) | P2 | lead + one infra member per pod | The tier and step budget both studies run at. **This is the gate** — no collection starts until it produces a usable cell. |

## Why calibration is shared

Intro week measured the random agent at `easy @ max_steps=30` and got a **0.0 win rate on every
episode and every seed**. Notebook 03 independently found the score moved in 1 of 20 episodes.

At that operating point every treatment effect is exactly 0 **by construction**, and nothing
raises an error. Both studies fail the same way, which is why the fix lives here rather than in
one pod.

```
easy   @  30   win rate 0.00   <- what intro week ran. Zero variance: unusable.
easy   @ 300   win rate 0.65   <- a real agent saturates. Unusable from the other side.
medium @ 300   win rate 0.15   <- low but non-zero, with headroom. Pilot here.
hard   @ any   win rate 0.00   <- floors everywhere tried.
```

Measured on the random agent, 20 tasks per cell. Full table and reasoning:
[`guide/studies/calibration.md`](../../guide/studies/calibration.md).

## Order of work

`P2_calibration.ipynb` runs **first**, before A9 and B9 produce numbers worth recording. Both
pod notebooks size their designs against the chosen step budget, so a cell chosen later means
redoing their arithmetic.

## House rules

- **Restart & Run All before committing.** Outputs are part of the deliverable.
- **If a notebook looks wrong after you open it, do not save it.** Jupyter sometimes writes back
  a stale autosave. Run `git checkout -- notebooks/shared/<file>.ipynb` and reopen.
- A change here affects both pods: tag one reviewer from each on the PR.
