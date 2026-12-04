# Study B set 1: independent replication

A second, independent collection of Study B set 1 (67 tasks). The canonical set 1 is
`results/study-b/set-1/` (canonical). This folder is kept apart so it is **not** pooled with the six
main sets by accident; pooling both would count set 1's tasks twice.

- Same code, model, step budget (300), p = 0.15, cap = 2, and per-task seeds as the canonical set.
- 35 / 67 won (52.2%), against the canonical set's 32 / 67 (47.8%) — a 3-task difference, well
  inside sampling noise on n = 67.
- `scripts/validate_set.py` passes with 0 failures and 0 warnings. Of the 834 genuine coin flips
  (post-cap `rand_prob = 1.0` rows excluded), 13.55% were treated against the design's 15%
  (z = −1.17); interventions landed at 29 distinct steps.
- Notebook: `pods/study-b/collection/collect_set_1_replication.ipynb`.
  Note: `pods/study-b/notes/set-1-replication.md`.

Useful as a replication check (run-to-run variation on identical tasks), not as extra
independent tasks.

> Moved from `results/study-b/replication/set-1/` so both replications share one
> convention. The notebook's recorded cell outputs still show the original path — they are the
> run's log and were deliberately left as collected.
