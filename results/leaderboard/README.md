# Leaderboard

Two append-only files, written by the training notebooks through `si.eval.leaderboard`:

| File | What it holds |
|---|---|
| `estimators.jsonl` | one row per member per estimator — Qini, PEHE, calibration, training time |
| `policies.jsonl` | one row per supervisor policy — DR value at a matched token budget, rescue and harm rates |

Both are empty until members run their notebooks. `make results` renders them into
[`../RESULTS.md`](../RESULTS.md), which is the artifact for the report.

## Why a module writes these and not you

Six people submitting six hand-rolled row shapes gives six incomparable numbers. The module
owns the schema and validates on submit, refusing the mistakes that would otherwise surface
as a nonsense leaderboard at the end of the quarter:

- a rate handed in as a percent (`45.0`) rather than a share (`0.45`)
- an unknown study name
- **a policy value with no `mean_tokens`** — H4 is defined at a *matched* token budget, so a
  value without its cost is not an answer to the hypothesis

Rows are append-only with an fsync, so two members submitting at once cannot clobber each
other and a killed kernel cannot leave half a row. Re-running your notebook **replaces** your
earlier entry at render time rather than adding a second one.

## Submitting

Your notebook's Part 5 does this. It looks like:

```python
from si.eval.leaderboard import EstimatorEntry, submit_estimator

submit_estimator(
    EstimatorEntry(
        person="yourname",
        study="study-a",
        model="x-learner",
        family="meta-learner",
        n_train=317,
        n_eval=79,
        qini=0.11,
        qini_baseline=0.03,
        train_seconds=12.4,
        notes="one sentence on what you found",
    )
)
```

Leave a field as `None` if you did not measure it. A missing number is honest; an invented one
is not.
