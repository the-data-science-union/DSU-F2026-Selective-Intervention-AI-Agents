# Study A — paired branching

**The question.** When we pause a run at the same moment and try each intervention from that
identical state, which ones help and which ones hurt?

## Design

Play a task to completion once to get a baseline. Pick two **branch points** along that
trajectory, and at each one clone the agent's state and run all three arms from it:

| Arm | Treatment |
|---|---|
| **T0** | Continue unchanged (a verified no-op) |
| **T1** | Reflect — inject a fixed self-check message for exactly one step |
| **T2** | Roll back three steps, rewinding the environment *and* truncating agent memory to match |

Because [`TextEnv.replay()`](../../src/si/env/base.py) restores state byte-identically by
re-applying the action prefix, all three arms start from the same state. The difference between
their outcomes is therefore the causal effect of the intervention at that state, with no
confounding from where the run happened to be.

Scale: **200 tasks → 396 branch points → 1,388 outcomes.** Each branch point carries all three
arms. The task pool is shared with Study B, so the two designs differ only in design.

## Collection

`collection/` holds three notebooks, one per third of the task pool. All three run identical
code on a disjoint slice; the split is computed by
[`si.data.partition`](../../src/si/data/partition.py), and each notebook verifies the three sets
neither overlap nor omit a task. Collection is resumable — a task counts as done only once its
outcome row lands, so an interruption re-runs that task rather than leaving half a trajectory in
the dataset.

Rows land in [`results/study-a/set-<n>/`](../../results/study-a/), which is tracked by git.
Per-set observations and data caveats are in [`notes/`](notes/README.md).

## Models trained on it

`training/` holds three notebooks, one per model family, all importing the same 17 features from
[`si.models.features`](../../src/si/models/features.py) so results land on one leaderboard:

| Notebook | Model |
|---|---|
| [`train_risk_baseline.ipynb`](training/train_risk_baseline.ipynb) | LightGBM risk baseline — the common approach, the one to beat |
| [`train_meta_learners.ipynb`](training/train_meta_learners.ipynb) | EconML meta-learners (T-learner, X-learner) |
| [`train_neural_tarnet.ipynb`](training/train_neural_tarnet.ipynb) | PyTorch TARNet (neural multi-head) |

The risk baseline is what makes the headline result legible: it predicts *failure* well
(AUC 0.828) while its score is uncorrelated with the *benefit* of intervening (r = −0.032).

Submitted rows are validated against [`si.eval.leaderboard`](../../src/si/eval/leaderboard.py)
and rendered into [`results/RESULTS.md`](../../results/RESULTS.md).

## Also here

| Where | What |
|---|---|
| `experiments/` | Experiment scripts from `make new-exp`, each exposing `main(cfg, ctx)` |
| [`../../src/si/studies/study_a.py`](../../src/si/studies/study_a.py) | The study's driver code |
