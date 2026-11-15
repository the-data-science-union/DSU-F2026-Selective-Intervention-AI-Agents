# results/

**The dataset.** Every member's collected rows, tracked by git so they arrive through pull
requests and accumulate on `main`.

```
results/
  study-a/
    set-1/  trace.jsonl  outcomes.jsonl
    set-2/  …
    set-3/  …
  study-b/
    set-1/  …  set-2/  …  set-3/  …
```

Six members, six folders. Each one holds a third of that study's tasks — the split is computed
by `si.data.partition`, so the three sets never overlap and never leave a task out.

| File | One line per |
|---|---|
| `trace.jsonl` | agent step — what it saw, what it did, which arm was in effect |
| `outcomes.jsonl` | finished run — success, steps used, tokens used |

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
