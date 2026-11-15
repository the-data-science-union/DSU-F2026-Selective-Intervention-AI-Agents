# Pod B workspace — Study B (micro-randomized)

**Pod B owns Study B.** This folder is Pod B's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-b PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Working notes, one file per person: `<your-name>-<topic>.md`. |

## Collecting your set

**Read [`../COLLECTION_PHASE.md`](../COLLECTION_PHASE.md) first** — it covers what
this phase is, both studies, the agent, and where results go.

The three of you each own one third of the tasks. Open the notebook for your set:

| Set | Owner | Notebook | Guide |
|---|---|---|---|
| 1 | _unassigned_ | [`collection/collect_set_1.ipynb`](collection/collect_set_1.ipynb) | [`guide/collection/study-b-set-1.md`](../../guide/collection/study-b-set-1.md) |
| 2 | _unassigned_ | [`collection/collect_set_2.ipynb`](collection/collect_set_2.ipynb) | [`guide/collection/study-b-set-2.md`](../../guide/collection/study-b-set-2.md) |
| 3 | _unassigned_ | [`collection/collect_set_3.ipynb`](collection/collect_set_3.ipynb) | [`guide/collection/study-b-set-3.md`](../../guide/collection/study-b-set-3.md) |

**Put your name in the Owner column** at the first pod meeting, so nobody ends up doing a set
twice and no set goes unrun.

All three run the identical code on a different slice of tasks. The split is computed by
`si.data.partition`, and the notebook checks that the three sets neither overlap nor leave a
task out.

**Study B draws the same task ids as Study A**, so the two studies differ only in design and can
be compared at synthesis.

Collection is resumable: stop whenever, re-run the cell, it picks up where it stopped. Your rows
land in `outputs/collections/study-b-set-<n>/`.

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
