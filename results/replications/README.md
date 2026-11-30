# results/replications/

**Independent re-runs of a set that was already collected.** Same tasks, same code, same
config — a different member, a different night, different sampling noise.

```
replications/
  study-b-set-1-mili/        67 tasks, 67 runs   (canonical: results/study-b/set-1/)
  study-b-set-2-shravani/    67 tasks, 67 runs   (canonical: results/study-b/set-2/)
```

Each folder holds the same two files as a canonical set (`trace.jsonl`, `outcomes.jsonl`) and
follows the same `src/si/data/schema.py`.

## Why they are kept out of `results/<study>/set-<n>/`

A replication covers tasks that are **already in the pooled dataset**. Pooling it alongside the
canonical set would count those 67 tasks twice, and nothing downstream would flag it — every
estimate would just quietly shift.

`scripts/pool_collections.py` resolves each set through `si.data.collect.results_dir(study, n)`,
which returns `results/<study>/set-<n>/` exactly. It does not glob, so a folder outside that
path cannot be pooled by accident. This directory is that safety margin made explicit: the
layout, not a filter, is what keeps the counting honest.

## What they are for

Run-to-run variation on identical tasks — the only measurement here that separates "this
partition is hard" from "this run was lucky". Both Study B replications landed within ~6 points
of their canonical set's success rate while agreeing on far fewer individual tasks, which is the
useful finding: the aggregate is stable, the per-task outcome is not.

| | Canonical | Replication | Per-task agreement |
|---|---|---|---|
| Study B set 1 | 47.8% (32/67) | 52.2% (35/67) | — |
| Study B set 2 | 46.3% (31/67) | 46.3% (31/67) | 29 of 67 identical |

Identical success *rates* with 29/67 identical *outcomes* is the headline: treat any single
task's result as one draw, never as a measurement.

## Naming

`<study>-set-<n>-<member>`. The study and set say what is being replicated; the member says
whose run it is. Both parts are needed — a second replication of the same set is expected, not
an edge case.

Per-folder detail lives in each folder's `README.md` and in the member's note under
`pods/<study>/notes/`.
