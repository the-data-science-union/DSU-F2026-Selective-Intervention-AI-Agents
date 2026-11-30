# Pod A workspace — Study A (branching)

**Pod A owns Study A.** This folder is Pod A's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-a PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Collection notes, one file per person per set: `<your-name>-set-<n>.md`. Start at [`notes/README.md`](notes/README.md) — it indexes every note and lists the data caveats recorded only there. |

## Collecting your set

**Read [`../COLLECTION_PHASE.md`](../COLLECTION_PHASE.md) first** — it covers what
this phase is, both studies, the agent, and where results go.

The three of you each own one third of the tasks. Open the notebook for your set:

| Set | Notebook | Guide |
|---|---|---|
| 1 | [`collection/collect_set_1.ipynb`](collection/collect_set_1.ipynb) | [`guide/collection/study-a-set-1.md`](../../guide/collection/study-a-set-1.md) |
| 2 | [`collection/collect_set_2.ipynb`](collection/collect_set_2.ipynb) | [`guide/collection/study-a-set-2.md`](../../guide/collection/study-a-set-2.md) |
| 3 | [`collection/collect_set_3.ipynb`](collection/collect_set_3.ipynb) | [`guide/collection/study-a-set-3.md`](../../guide/collection/study-a-set-3.md) |

**Claim your set in the notebook itself.** The first cell asks for your name and will not
let you past it; tell the pod which set you took so nobody doubles up.

All three run the identical code on a different slice of tasks. The split is computed by
`si.data.partition`, and the notebook checks that the three sets neither overlap nor leave a
task out.

Collection is resumable: stop whenever, re-run the cell, it picks up where it stopped. Your rows
land in `results/study-a/set-<n>/`, which is tracked by git.

Related folders for Pod A:

| Where | What |
|---|---|
| `notebooks/pod-a/` | Collection notebooks, plus simulation and checking notebooks |
| `guide/studies/study-a.md` | The design doc Pod A writes (task A6) |
| `src/si/studies/study_a.py` | The study code Pod A implements |

**A note on names.** The folder is `study-a` and the team code is `study-a` because that string
is what the runner, the configs, the W&B run names and the `study` column in the trace schema all
use. "Pod A" is the group of people; "Study A" is what they build. One pod, one study.

Run an experiment:

```bash
make new-exp TEAM=study-a PERSON=<your-name> NAME=<experiment_name>
make run EXP=study-a/<experiment_name>
```

## Training the supervisor

**Read [`../TRAINING_PHASE.md`](../TRAINING_PHASE.md) first** — it covers what the supervisor
is, the two stages, and the four facts about this data that produce plausible wrong answers
rather than errors.

Collection is done. All three of you now train on the **same** pooled Study A data and
differ by *model*, not by data: 396 branch points split three ways would be too thin to fit
anything. Your result lands on a shared leaderboard, which is how the pod answers "which
estimator can we trust?"

| Who | Model | Notebook |
|---|---|---|
| `ved` | Risk baseline (LightGBM) | [`training/train_risk_baseline_ved.ipynb`](training/train_risk_baseline_ved.ipynb) |
| `sahil` | Meta-learners (EconML) | [`training/train_meta_learners_sahil.ipynb`](training/train_meta_learners_sahil.ipynb) |
| `om` | Neural multi-head (PyTorch TARNet) | [`training/train_neural_tarnet_om.ipynb`](training/train_neural_tarnet_om.ipynb) |

Run the cells in order. Each `TODO` is yours; the cell after it checks your answer. You finish
by submitting one row to the leaderboard and writing answers to the six questions in
`notes/<you>-training.md`, then opening a pull request with both.

`make results` renders `results/RESULTS.md` from every row submitted so far.
