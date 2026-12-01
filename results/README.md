# results/

**The dataset.** Every member's collected rows, tracked by git so they arrive through pull
requests and accumulate on `main`.

```
results/
  study-a/        set-1/  set-2/  set-3/     the branching study, 200 tasks
  study-b/        set-1/  set-2/  set-3/     the micro-randomized study, 200 tasks
  replications/   independent re-runs of an already-collected set
  ground-truth/   held-out states replayed many seeds per arm
```

Each of a study's three sets holds a third of that study's tasks — the split is computed by
`si.data.partition`, so the three sets never overlap and never leave a task out.

Only `study-a/set-<n>/` and `study-b/set-<n>/` are pooled. `replications/` holds re-runs of
tasks that are already in the pooled dataset, and `ground-truth/` is a different design
(repeated seeds per state, not one run per task); each has its own `README.md`. Status for
every folder lives in `docs/CURRENT_STATE.md`, not here.

| File | One line per |
|---|---|
| `trace.jsonl` | agent step — what it saw, what it did, which arm was in effect |
| `outcomes.jsonl` | finished run — success, steps used, tokens used |

One exception: `ground-truth/trace.jsonl` is gitignored. At 5 seeds per (state, arm) that trace
is 57 MB, past GitHub's 50 MB warning threshold, and no analysis reads it — see that folder's
`README.md`. Its `outcomes.jsonl` is committed and carries every number the project reports.

Both follow `src/si/data/schema.py`, which is what lets six people's work concatenate into one
dataset.

## Why these are in git when `outputs/` is not

`outputs/` holds run folders and scratch: regenerable, and nobody needs yours. These files are
the opposite — they are the thing the project exists to produce, they took real money to make,
and the whole team needs them.

Keeping them here means a member collects on their branch, opens a pull request, and their
third of the study lands on `main` with their notebook. Six branches merge and the dataset
assembles itself. No upload step, no artifact to chase, no laptop holding the only copy.

Size is why this is safe: a trace row is ~580 bytes, so a 67-task set is ~19 MB and the whole
project ~97 MB — under GitHub's per-file limit, and JSONL compresses well.

## Writing to it

The notebook does this for you:

```python
from si.data.collect import CollectionStore

store = CollectionStore.for_member("study-a", 2)  # -> results/study-a/set-2/
```

Appends one task at a time and flushes, so stopping and resuming is safe. A task counts as done
only once its **outcome** row lands — so a task interrupted halfway is re-run rather than left
in the dataset as half a trajectory.

**Never edit these files by hand.** They are append-only, and a hand-edit is invisible to
everything downstream.

## Reading it back

```python
import pandas as pd

trace = pd.read_json("results/study-a/set-2/trace.jsonl", lines=True)
```

To pool every set into one file per study:

```bash
python scripts/pool_collections.py
```

That writes `data/pooled/<study>/` and checks the six sets really do partition the task list —
a duplicated task double-counts in every estimate, and nothing else would tell you.

It resolves each set through `si.data.collect.results_dir(study, n)`, which returns
`results/<study>/set-<n>/` exactly — it does not glob. That is why a replication kept anywhere
else cannot be pooled by accident.

`data/pooled/` is gitignored: it is regenerable from the tracked sets by the command above, so
it is never committed.
