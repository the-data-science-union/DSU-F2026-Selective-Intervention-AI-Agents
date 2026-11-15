# Pod A workspace — Study A (branching)

**Pod A owns Study A.** This folder is Pod A's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-a PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Working notes, one file per person: `<your-name>-<topic>.md`. |

## Collecting your set

**Read [`../COLLECTION_PHASE.md`](../COLLECTION_PHASE.md) first** — it covers what
this phase is, both studies, the agent, and where results go.

The three of you each own one third of the tasks. Open the notebook for your set:

| Set | Owner | Notebook | Guide |
|---|---|---|---|
| 1 | _unassigned_ | [`collection/collect_set_1.ipynb`](collection/collect_set_1.ipynb) | [`guide/collection/study-a-set-1.md`](../../guide/collection/study-a-set-1.md) |
| 2 | _unassigned_ | [`collection/collect_set_2.ipynb`](collection/collect_set_2.ipynb) | [`guide/collection/study-a-set-2.md`](../../guide/collection/study-a-set-2.md) |
| 3 | _unassigned_ | [`collection/collect_set_3.ipynb`](collection/collect_set_3.ipynb) | [`guide/collection/study-a-set-3.md`](../../guide/collection/study-a-set-3.md) |

**Put your name in the Owner column** at the first pod meeting, so nobody ends up doing a set
twice and no set goes unrun.

All three run the identical code on a different slice of tasks. The split is computed by
`si.data.partition`, and the notebook checks that the three sets neither overlap nor leave a
task out.

Collection is resumable: stop whenever, re-run the cell, it picks up where it stopped. Your rows
land in `outputs/collections/study-a-set-<n>/`.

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
