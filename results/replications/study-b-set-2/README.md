# Study B set 2: independent replication

A second, independent collection of Study B set 2 (`medium/task_2067` to `medium/task_2133`,
67 tasks). The canonical set 2 is `results/study-b/set-2/` (canonical). This folder is kept apart so
it is **not** pooled with the six main sets by accident; pooling both would count set 2's tasks
twice.

- Same code, model, step budget (300), p = 0.15, cap = 2, and per-task seeds as the canonical set.
- 31 / 67 won (46.3%), the same as the canonical set, but these are different runs: only 29 of
  the 67 tasks ended with the same success and step count.
- Notebook: `pods/study-b/collection/collect_set_2_replication.ipynb`.
  Note: `pods/study-b/notes/set-2-replication.md`.

Useful as a replication check (run-to-run variation on identical tasks), not as extra
independent tasks.
