# Study B training: excursion effects (Mili)

Notebook: `pods/study-b/training/train_excursion_mili.ipynb`. Model: an IPW-weighted logistic GLM, `success ~ treated + stall + treated × stall`, weighted by `1 / rand_prob` and fitted on the 2,319 `treatable` decision points (342 treated, 199 runs). Standard errors are clustered by `run_id`. The stall feature is `max_repeat_recent`, z-scored (mean 2.97, SD 1.66 repeats in the recent window).

| Term | Coef (log-odds) | SE | z | 95% CI |
|---|---|---|---|---|
| treated (main effect at average stall) | +0.140 | 0.137 | +1.03 | −0.13 to +0.41 |
| stall | −0.133 | 0.120 | −1.11 | −0.37 to +0.10 |
| **treated × stall (H3)** | **−0.225** | 0.141 | **−1.60** | −0.50 to +0.05 |

The same model on the risk-difference scale (IPW-weighted linear probability, run-clustered) gives a main effect of +3.6 points (SE 3.2) and an interaction of −5.1 points per SD (SE 2.9, z = −1.72). Refitting with `var_weights` instead of `freq_weights` gives identical estimates. statsmodels warns that clustered SEs are "not fully supported" with `freq_weights`, but the conclusion does not depend on that choice.

**H3 is not supported.** The interaction is not significant, and its sign is the opposite of H3: intervening looks, if anything, *less* useful once the agent is repeating itself. That matches what the Study A data shows (T1 −0.4 early vs −6.6 late).

## 1. What does the model predict: failure risk, or the benefit of intervening?

The benefit. The `treated` and `treated × stall` terms describe how the probability of success changes when we intervene, as a function of stall state: τ(stall) = P(success | treat, stall) − P(success | continue, stall). The `stall` term alone is the risk part, and it is a nuisance here. The difference matters because a risk model would send the supervisor to the most-stuck runs. Those are exactly the states where this model says intervening does not help more and may help less, so they look like lost causes rather than saveable runs.

## 2. How many decision points carried signal, and how far can a per-state estimate be trusted?

Only **2,319 of 12,706** decision points (18.3%) are usable. The rest come after a run used both interventions (`rand_prob = 1.0`), so there was no counterfactual. Of the usable rows, **342** were treated, from **199 runs**. Since `success` is a run-level label and errors are clustered by run, the effective sample is closer to 199 runs than to 2,319 rows, and most of the information comes from the 342 treated points. That supports one or two effect modifiers at most. It is enough to estimate a sign for a single interaction, and here not even that significantly. Per-state estimates should not be trusted. Another reason: each treated row's outcome also reflects the run's *other* intervention, because most runs use both, so this is the effect of treating at this point under the trial's own policy rather than a clean per-state effect.

## 3. Did the model beat the constant-effect baseline?

**Not convincingly.** Cross-fitted by task (5 folds), the 20% of rows with the highest out-of-fold τ̂ had an IPW effect of **+0.107**, against **+0.038** for a constant-effect model (the effect over all usable rows). The lift is +0.069, but the **run-bootstrap 95% CI is −0.037 to +0.192**, so it crosses zero. It also fades at wider slices (+0.048 for the top 30%, +0.036 for the top 50%, the same as baseline). With one stall feature, "top 20%" just means "least repetitive states", and that rests on 68 treated rows. By the preregistration's own terms this is a failure to establish ranking ability (H2) for this model. I submitted the numbers to the leaderboard as measured, with that caveat in `notes`.

## 4. What would I change with twice the data?

Not more of the same trial. Two design changes matter more than raw size:

- **Raise or remove the 2-intervention cap, or make decision points adaptive.** 81.7% of rows are wasted after the cap, and the cap runs out early, so late and high-stall states are rarely randomized. That is exactly the cell H3 needs. Triggering decision points on repetition (for example, 3 repeats with no score change) would randomize where the question lives.
- **More seeds per task.** My set 1 replication found that 19 of 67 tasks (28%) changed outcome between two runs with identical code. Run-level labels are noisy, and repeated runs per task would separate task difficulty from luck.

With the data we have, I would add a second modifier (`repeat_ratio`, or the score-progress features) only alongside regularization and a pre-specified test, not a feature search.

## 5. One number for the report, and its caveat

**Treated × stall = −0.22 log-odds per SD of recent repetition (95% CI −0.50 to +0.05; −5.1 points on the risk-difference scale), so H3 is not supported.** Caveat: the late and high-stall cell is thin by design, because the cap makes most interventions land by step ~40. "No evidence that intervening helps more when stalled" is therefore partly a statement about where this trial could randomize, not proof that late interventions cannot help.

## Issue found along the way

All six training notebooks were generated with each line's newline stripped (`scripts/make_training_notebooks.py:57` and `:68` use `text.strip("\n").split("\n")`), so Jupyter joins every cell into one line and the first code cell fails with a syntax error. I repaired only my own notebook. The generator fix is `.splitlines(keepends=True)`, followed by re-running `make notebooks`.
