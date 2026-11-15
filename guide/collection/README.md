# Collection guides

One guide per member. Six people collect data; each owns a third of one study's tasks.

| Study | Set 1 | Set 2 | Set 3 |
|---|---|---|---|
| A — branching | [study-a-set-1](study-a-set-1.md) | [study-a-set-2](study-a-set-2.md) | [study-a-set-3](study-a-set-3.md) |
| B — micro-randomized | [study-b-set-1](study-b-set-1.md) | [study-b-set-2](study-b-set-2.md) | [study-b-set-3](study-b-set-3.md) |

Each guide points at one notebook under `notebooks/pod-a/` or `notebooks/pod-b/`. That notebook
is the work: environment check, task partition, one run watched live, schema validation, the
full collection, and a round of analysis on what came out.

## How the pieces fit

| Piece | Where |
|---|---|
| Who owns which tasks | `si.data.partition` — computed, not assigned |
| Writing rows, and resume | `si.data.collect` |
| The row format | `si.data.schema` — shared by both studies |
| Watching a run | W&B, project `si-collection`, grouped by study |
| The dataset | `outputs/collections/<label>/*.jsonl` |

W&B is where members watch their runs. The dataset is the JSONL on disk, and it does not depend
on W&B being reachable — a member whose W&B setup is broken still produces valid data.

## Regenerating

These files and the six notebooks are generated, so the three sets in a pod cannot drift apart:

```bash
make notebooks
```

Edit `scripts/make_collection_notebooks.py`, not the generated files.
