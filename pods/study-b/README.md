# Pod B workspace — Study B (micro-randomized)

**Pod B owns Study B.** This folder is Pod B's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-b PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Collection notes, one file per person per set: `<your-name>-set-<n>.md`. Start at [`notes/README.md`](notes/README.md) — it indexes every note and lists the data caveats recorded only there. |

## Collecting your set

**Read [`../COLLECTION_PHASE.md`](../COLLECTION_PHASE.md) first** — it covers what
this phase is, both studies, the agent, and where results go.

The three of you each own one third of the tasks. Open the notebook for your set:

| Set | Notebook | Guide |
|---|---|---|
| 1 | [`collection/collect_set_1.ipynb`](collection/collect_set_1.ipynb) | [`guide/collection/study-b-set-1.md`](../../guide/collection/study-b-set-1.md) |
| 2 | [`collection/collect_set_2.ipynb`](collection/collect_set_2.ipynb) | [`guide/collection/study-b-set-2.md`](../../guide/collection/study-b-set-2.md) |
| 3 | [`collection/collect_set_3.ipynb`](collection/collect_set_3.ipynb) | [`guide/collection/study-b-set-3.md`](../../guide/collection/study-b-set-3.md) |

**Claim your set in the notebook itself.** The first cell asks for your name and will not
let you past it; tell the pod which set you took so nobody doubles up.

All three run the identical code on a different slice of tasks. The split is computed by
`si.data.partition`, and the notebook checks that the three sets neither overlap nor leave a
task out.

**Study B draws the same task ids as Study A**, so the two studies differ only in design and can
be compared at synthesis.

Collection is resumable: stop whenever, re-run the cell, it picks up where it stopped. Your rows
land in `results/study-b/set-<n>/`, which is tracked by git.

Related folders for Pod B:

| Where | What |
|---|---|
| `notebooks/pod-b/` | Collection notebooks, plus simulation and checking notebooks |
| `guide/studies/study-b.md` | The design doc Pod B writes (task B6) |
| `src/si/studies/study_b.py` | The study code Pod B implements |

**A note on names.** The folder is `study-b` and the team code is `study-b` because that string
is what the runner, the configs, the W&B run names and the `study` column in the trace schema all
use. "Pod B" is the group of people; "Study B" is what they build. One pod, one study.

Run an experiment:

```bash
make new-exp TEAM=study-b PERSON=<your-name> NAME=<experiment_name>
make run EXP=study-b/<experiment_name>
```

## Training the supervisor

**Read [`../TRAINING_PHASE.md`](../TRAINING_PHASE.md) first** — it covers what the supervisor
is, the two stages, and the four facts about this data that produce plausible wrong answers
rather than errors.

Collection is done. All three of you now train on the **same** pooled Study B data and
differ by *model*, not by data: 396 branch points split three ways would be too thin to fit
anything. Your result lands on a shared leaderboard, which is how the pod answers "which
estimator can we trust?"

| Who | Model | Notebook |
|---|---|---|
| `mili` | Excursion effects (statsmodels) | [`training/train_excursion_mili.ipynb`](training/train_excursion_mili.ipynb) |
| `shravani` | Off-policy evaluation (IPW / DR) | [`training/train_ope_shravani.ipynb`](training/train_ope_shravani.ipynb) |
| `om` | Policy comparison and Qini | [`training/train_policy_qini_om.ipynb`](training/train_policy_qini_om.ipynb) |

Run the cells in order. Each `TODO` is yours; the cell after it checks your answer. You finish
by submitting one row to the leaderboard and writing answers to the six questions in
`notes/<you>-training.md`, then opening a pull request with both.

`make results` renders `results/RESULTS.md` from every row submitted so far.
