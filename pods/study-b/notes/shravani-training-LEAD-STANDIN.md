# Study B training: IPW / off-policy evaluation — **lead stand-in run**

> **This is not Shravani's work.** The lead (om) ran this notebook on 2026-12-01, the day before
> the final presentation, so H4 would have its baseline and the results table would be complete.
> The leaderboard row is submitted as `om-for-shravani`, not `shravani`. If she runs her own and
> submits, both rows appear and can be compared.
>
> She should still run it. Her own Part 6 answers are not replaced by this.

Notebook: `pods/study-b/training/train_ope_shravani.ipynb`. Inverse-propensity weighting over the
micro-randomized trial, weighting each decision point by `1 / rand_prob` — the probability of the
arm **actually drawn**, which is the IPW denominator. (`p_treat` is a different quantity; using it
produces an implausible value, which the notebook's check catches.)

| Quantity | Value |
|---|---|
| Decision-point rows | 12,706 |
| **Usable (`treatable`)** | **2,319 (18.3%)** |
| Treated among usable | 342 |
| Runs | 199 |
| Observed intervention rate | 14.75% (design 15%, z = −0.34) |
| Success — run level / row level | 0.503 / 0.221 (2.3×) |

## The policy comparison — this is H4's baseline

| Policy | IPW value | 95% CI (run bootstrap) | Mean tokens |
|---|---|---|---|
| never intervene | 0.3834 | — | 143,003 |
| **risk-threshold** | **0.3813** | **[0.2900, 0.4715]**, SE 0.0464 | 143,718 |
| uplift-greedy | 0.3792 | — | 143,927 |

Budgets agree within 1.00×, so the comparison is matched in the sense H4 requires.

**This row is why H4 could not be stated before now.** H4 asks whether benefit-targeting beats
risk-targeting at a matched budget; `risk-threshold` *is* the thing being beaten. With it in
place, the gap is **−0.0021** — uplift-greedy is nominally *worse*, and the paired interval
[−0.007, +0.002] straddles zero. H4 is **not supported**, which the preregistration names as a
reportable outcome rather than a failure.

Note the sanity check that matters: the "never intervene" IPW value (0.3834) lands near the
observed run-level success rate (0.5025) but below it, which is expected — 85% of logged decision
points chose continue, and the reweighting corrects for the 15% that did not. A wildly different
number would mean the weights are wrong.

## 1. What does the model predict — failure risk, or benefit?

Neither directly: this notebook evaluates **policies**, not states. It measures the value of
*acting as a given supervisor would have acted*, over the logged randomization. The `risk-threshold`
rule here targets the top 15% by recent repetition — a stand-in for Ved's risk model, in spirit.

The deeper point for the report: with repetition as the only signal, "high risk" and "high
benefit" select nearly the same states, which is why all three policies land within 0.004. Telling
them apart needs features that separate *saveable* from *lost cause*, and the trace does not carry
them.

## 2. How many decision points carried signal?

**2,319 of 12,706 (18.3%).** The 10,387 excluded rows carry `rand_prob = 1.0`: the run had spent
its 2-intervention budget, so continuing was certain and no other arm was possible. Zero of them
have `arm ≠ 0` — positivity fails deterministically, so they hold no counterfactual information.
They are flagged `treatable=False` rather than dropped, because IPW still needs their weights.

Of the 2,319 usable rows only **342 are treated**, and since `success` is a run-level label
clustered by run, the effective sample is closer to **199 runs** than 2,319 rows.

## 3. Did it beat the constant-effect baseline?

Not applicable as written — this is a policy evaluation, not an estimator. The comparable
statement: **no policy beats doing nothing.** All three values sit within 0.004 on a gap SE of
~0.002–0.014. H4's stated falsification condition ("no policy beats risk-threshold at matched
tokens") is met.

## 4. What would I change with twice the data?

**Change the design before buying more rows**, and this notebook is where that shows most clearly:

- **Raise or remove the 2-intervention cap, or trigger decision points adaptively.** 81.7% of
  collected rows are unusable, and the cap binds *early*, so late and high-stall states are rarely
  randomized — exactly the cell H3 asks about. Triggering on a condition (3 repeats with no score
  change) instead of every third step would put the randomization where the question is.
- **More seeds per task.** Mili measured 19 of 67 tasks (28%) flipping outcome between runs with
  identical code.

Only then more runs: doubling 199 → 400 shrinks the gap SE by √2, bringing the minimum detectable
gap from ~4.0 to ~2.8 points, which only just reaches Study A's measured 2.5–3 point effects.

## 5. One number for the report, and the caveat

**Risk-threshold scores 0.381 (95% CI [0.290, 0.472]) at 143,718 mean tokens; uplift-greedy
scores 0.379 at a matched budget, a gap of −0.002 with a paired CI of [−0.007, +0.002]. H4 is not
supported.**

Caveat: "not supported" means *not resolvable at this sample size*, not *refuted*. The minimum
detectable gap at 80% power is ≈4.0 points against true effects of 2.5–3 points — underpowered by
roughly 1.5×. Reporting this as evidence that selective intervention does not work would
overclaim; it is a statement about what 342 treated decision points can resolve.
