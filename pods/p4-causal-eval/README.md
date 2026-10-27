# P4 · Causal evaluation

## What this pod owns
Clustered average effects, ground-truth scoring, Qini curves, doubly robust off-policy
evaluation, and excursion effects (with the lead).

## Mini-study
*Which estimators can we trust?* All estimators scored on the ground-truth subset.

## Promotes into
`src/si/eval/`

## Where it runs
Laptop or Codespaces. Data rung 1 (known truth) first, then rungs 3-4 (see
[SETUP.md](../../SETUP.md)).

## Reading path
Gutierrez & Gérardy (uplift) → Dudík et al. (doubly robust evaluation) → distal causal
excursion effects (links in [guide/project-overview.md](../../guide/project-overview.md)).

## First-week tasks
- Finish setup and the smoke tests.
- Work through the simulated-data notebook with P3 once it is published.
