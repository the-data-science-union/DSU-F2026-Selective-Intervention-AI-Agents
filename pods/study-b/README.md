# Study B — micro-randomized trial

**The question.** When a supervisor steps in at random moments throughout a run, how does the
effect of intervening depend on *when* it happens?

## Design

Play each task once. At every third step, flip a weighted coin: with probability `p` intervene
(reflect or roll back), otherwise continue. The probability each arm was drawn with is recorded
on the row as `rand_prob`, which is what makes the analysis causal — the effect is identified
**within** a run from the known randomization, never by comparing treated runs against untreated
ones.

That distinction matters here. Untreated runs are 100% successful, but only because a run escapes
treatment by *finishing before the coin can land* (median 10 steps against 300 for treated runs).
A naive treated-vs-untreated contrast reads as massive intervention harm and is pure selection on
run length.

Scale: **200 tasks → 200 runs → 12,706 decision points.** Of those, 81.7% carry `rand_prob = 1.0`
— the intervention cap, where continuing was certain and no other arm was possible, so positivity
fails deterministically. The usable sample is **2,319 decision points**, 342 of them treated;
[`load_study_b`](../../src/si/data/loader.py) flags the rest `treatable=False` rather than
dropping them, because inverse-probability weighting still needs their weights.

The task pool is shared with Study A, so the two designs differ only in design.

## Collection

`collection/` holds three notebooks, one per third of the task pool, plus two independent
**replications** that re-collected sets 1 and 2 from scratch to check reproducibility. Set 2
matched exactly at 46.3%; set 1 landed within 4.5 pts. Those runs are in
[`results/replications/`](../../results/replications/).

The split is computed by [`si.data.partition`](../../src/si/data/partition.py) and verified
disjoint and covering. Collection is resumable. Rows land in
[`results/study-b/set-<n>/`](../../results/study-b/); per-set observations and data caveats are
in [`notes/`](notes/README.md).

## Models trained on it

`training/` holds three notebooks, sharing the same feature set as Study A's so every result
lands on one leaderboard:

| Notebook | Model |
|---|---|
| [`train_excursion.ipynb`](training/train_excursion.ipynb) | Causal excursion effects (statsmodels, IPW-weighted) |
| [`train_ope.ipynb`](training/train_ope.ipynb) | Off-policy evaluation (IPW / DR) |
| [`train_policy_qini.ipynb`](training/train_policy_qini.ipynb) | Policy comparison and Qini curves |

Together these answer the project's headline comparison: does a supervisor targeting predicted
*benefit* beat one targeting predicted *failure*, at a matched token budget? Measured gap
**−0.002**, paired CI [−0.007, +0.002] — not supported, and qualified by a minimum detectable
gap of 4.0 pts against true effects of 2.5–3 pts.

## Also here

| Where | What |
|---|---|
| `experiments/` | Experiment scripts from `make new-exp`, each exposing `main(cfg, ctx)` |
| [`../../src/si/studies/study_b.py`](../../src/si/studies/study_b.py) | The study's driver code |
