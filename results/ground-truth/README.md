# results/ground-truth/

**Held-out states replayed many times per arm, so the true effect at that state is observed
rather than estimated.** This is the slice that scores a CATE estimator against a known answer.

Why it exists: Study A runs ONE seed per (state, arm), so a per-state effect is a single
Bernoulli difference in {−1, 0, +1} — unestimable. Replaying the same restored state
`seeds_per_arm` times per arm makes the observed difference the effect at that state, with no
modelling assumptions.

- Collector: `scripts/collect_ground_truth.py` · Config: `configs/study/ground_truth.yaml`
- Target: **40 states × 3 arms × 5 seeds = 600 continuations**
- States are held out from Study A's branch points — same tasks, branch steps Study A did not
  use — so this is not a re-run of training data.
- Same schema as every other folder here (`src/si/data/schema.py`), so it loads the same way.

## Only `outcomes.jsonl` is committed

`trace.jsonl` is **deliberately not in git** (it is in `.gitignore`). It is 57 MB — past
GitHub's 50 MB warning threshold — and nothing in the project reads it: the per-state taus, the
arm rates, PEHE scoring and the cross-design check in `results/RESULTS.md` all come from
`outcomes.jsonl`, which is 127 KB and committed. Keeping the trace would have cost every member
a 57 MB clone for a file none of their notebooks open.

For the record, the run that produced the committed outcomes: 76,511 trace rows,
sha256 `e14f3998088eb03c2d60f5c0…`. Regenerate with `python scripts/collect_ground_truth.py`
if a step-level audit is ever needed — the collector is deterministic per (state, arm, seed).

## Status: COMPLETE — 40 of 40 states

Finished 2026-11-30 after 21.58 h. **600 of 600 continuations**, 76,511 trace rows, every state
complete at 15 outcome rows (3 arms x 5 seeds), no partial states, arms exactly balanced at 200
rows each. No duplicate `run_id`s, no zero-token outcomes, zero collector failures. Cost $2.47.

Read the count off the files rather than this line, in case the folder is ever extended:

```bash
echo $(( $(wc -l < results/ground-truth/outcomes.jsonl) / 15 ))/40
```

The collector is resumable -- a state counts as done only once all `arms x seeds` outcome rows
land -- so an interrupted run continues from the last complete state rather than starting over.
It survived one ~22-minute stall mid-run with no intervention and no lost rows.

### What this slice can and cannot be used for

**Can:** score a CATE estimator against a known answer in aggregate. That is the job it was
built for, and the 40 states deliver it.

**Cannot:** give a precise per-state effect. At 5 seeds per arm the per-state SD is ~0.31, so a
single state's tau carries real noise. Simulated before collection started: 5 seeds does not
make per-state effects estimable, it makes the *aggregate* check possible.

**Only 27 of the 40 states can discriminate between estimators.** 13 are degenerate -- every arm,
every seed identical -- so their true tau is 0 by construction and any estimator scores the same
on them. Degeneracy is bimodal and has two different causes, so a single summary of "where" they
occur is misleading:

| Kind | n | Branch steps | What happened |
|---|---|---|---|
| always-win | 3 | 4, 16, 27 | every arm won all 5 seeds -- branch early and the task is still easy from there |
| always-lose | 10 | 5 – 293 | every arm lost all 5 seeds -- the agent was never going to finish, early or late |

The informative states sit at a median branch step of 102, between the two. Report the two
kinds separately: a combined median of "where degenerate states occur" flips depending on which
kind landed last, and reporting one direction for both is wrong in one of them.

### Results (40 states, 600 continuations)

| Arm | Won | Rate |
|---|---|---|
| T0 continue | 78 / 200 | 39.0% |
| T1 reflect | 63 / 200 | 31.5% |
| T2 rollback | 66 / 200 | 33.0% |

Per-state effects, which is what the slice exists to provide:

| | mean | sd | distinct values | range | interior values |
|---|---|---|---|---|---|
| tau_T1 | −0.0750 | 0.2426 | 12 | [−0.80, +0.40] | 17 / 40 |
| tau_T2 | −0.0600 | 0.2610 | 13 | [−0.80, +0.60] | 24 / 40 |

"Interior" means a tau strictly between −1 and +1 — a value Study A's single seed per (state,
arm) **cannot produce**, since there each tau is one Bernoulli difference in {−1, 0, +1}. Those
41 interior values across the two arms are the information this slice adds.

Both arms land below continuing, by 7.5 and 6.0 points. That agrees in direction with Study A's
paired estimates (T1 −2.5 pts, T2 −3.0 pts over 396 branch points) and with Study B's null — so
three independent designs point the same way. No clustered interval is computed here; treat
these as descriptive until an estimator is scored against them.

Both interventions score **below** continuing, by 8 and 7 points. Treat that as directional
only: these are 190 continuations per arm over 38 states, the per-state SD is ~0.31, and no
clustered interval is computed here. It points the same way as Study A's paired estimates
(T1 -4.5, T2 -7.5 points) and Study B's null, which is why it is worth stating -- three designs
disagreeing would be the more interesting result.

## Reading it

A state is identified by `(task_id, branch_step)`; its 15 rows share that state and differ in
`arm` and `seed`. The per-arm success mean at a state is the quantity of interest, and the
difference between arms is the true effect there.

Honest limit, measured by simulation before the collector was written: at 5 seeds the per-state
SD is still ~0.31, so this does **not** make individual per-state effects precise. Its value is
the aggregate check — does an estimator recover roughly the right answer where the answer is
known.
