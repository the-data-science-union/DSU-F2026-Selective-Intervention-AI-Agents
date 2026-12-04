# Study B training: policy comparison and Qini

Notebook: `pods/study-b/training/train_policy_qini.ipynb`. This is the assembly job rather
than a new estimator: an IPW Qini-style curve over the usable decision points, then three
supervisors evaluated off-policy at a matched token budget.

All estimates use `1 / rand_prob` as the IPW weight — the probability of the arm **actually
drawn**, which is exactly the inverse-propensity denominator. `p_treat` is not that quantity and
using it is the standard way to get an implausible value here.

| Quantity | Value |
|---|---|
| Decision-point rows | 12,706 |
| **Usable (`treatable`)** | **2,319 (18.3%)** |
| Treated among usable | 342 |
| Runs | 199 |
| Observed intervention rate | 14.75% (design 15%, z = −0.34) |
| Success, run-level | 0.503 |
| Success, row-level | 0.221 |

## The policy comparison

| Policy | IPW value | Mean tokens | Interv. rate |
|---|---|---|---|
| never intervene | **0.3834** | 143,003 | 0% |
| risk-threshold (top 15% by recent repetition) | 0.3813 | 143,718 | 16.3% |
| uplift-greedy (repetition + stall, tuned to ~15%) | 0.3792 | 143,927 | 15.7% |

Budgets agree within 1.01×, so the comparison is matched in the sense H4 requires.

**No targeting rule beats never intervening.** What decides a comparison between two policies
is the uncertainty of their *gap*, not of each value. The policies are scored on the same rows,
so most of each value's uncertainty (SE ≈ 0.046 from a 1,000-resample run bootstrap) cancels in
the difference. The notebook bootstraps the gaps directly:

| Contrast | Gap | 95% run-bootstrap CI | Gap SE |
|---|---|---|---|
| uplift-greedy − risk-threshold | −0.0021 | [−0.0066, +0.0019] | ≈ 0.002 |
| uplift-greedy − never | −0.0042 | [−0.0313, +0.0226] | ≈ 0.014 |

Both intervals straddle zero. This is the Study B counterpart of Study A's negative ATE, and it
is the same finding from an independent design.

## The Qini curve

Five bins, not ten: with 342 treated rows spread across the usable set, deciles leave bins with
no treated row and the "curve" degenerates into three points. Per-bin IPW effects, ranked by
`max_repeat_recent`:

| Bin | IPW effect |
|---|---|
| 0 | +0.0987 |
| 1 | +0.1149 |
| 2 | −0.0081 |
| 3 | +0.0215 |
| 4 | −0.0541 |

**The curve is not monotonic.** Bins 0–1 do beat bins 3–4, which is the direction a working
ranker would show, but bin 2 sits below bin 3 and the whole range is ±0.11 on bins holding ~68
treated rows each. I would not report this as evidence of ranking ability. It is consistent with
the excursion model's independent finding from the excursion model, whose top-20% lift of +0.069 carries a
run-bootstrap CI of [−0.037, +0.192].

## 1. What does my model predict: failure risk, or the benefit of intervening?

Neither, strictly — this notebook evaluates *policies* rather than fitting an estimator. What it
measures is the benefit of a decision **rule**: the IPW value of acting as a given supervisor
would have acted, over the logged randomization.

The distinction still bites in how the rules are built. `risk-threshold` targets states that
look likely to fail (high recent repetition); `uplift-greedy` targets states where intervening
is predicted to pay. On this data they select nearly the same states and score the same, which
is itself informative: with only repetition as a signal, "high risk" and "high benefit" are not
separable. Separating them needs a feature set that distinguishes *saveable* from *lost cause*,
and the trace does not currently carry one.

## 2. How many decision points carried signal, and how far can a per-state estimate be trusted?

**2,319 of 12,706 (18.3%).** The 10,387 excluded rows carry `rand_prob = 1.0`: the run had spent
its 2-intervention budget, so continuing was certain and no other arm was possible. Zero of them
have `arm ≠ 0`, so positivity fails deterministically — they are not merely noisy, they contain
no counterfactual information. They are flagged `treatable=False` rather than dropped because
IPW still needs the weights.

Of the 2,319, only **342 are treated**, and because `success` is a run-level label clustered by
run, the effective sample is closer to **199 runs** than to 2,319 rows. That supports a
population-level policy value and one or two effect modifiers. It does not support per-state
estimates.

A second limit, which I think is underweighted in the project so far: most treated runs use
*both* interventions, so a treated row's outcome also reflects the other intervention in that
run. These are excursion effects under the trial's own policy, not clean per-state effects.

## 3. Did my model beat the constant-effect baseline?

**No, and neither did the risk baseline.** All three policies land within 0.004 of each other,
and both gap intervals straddle zero. H4's stated falsification condition — "no policy beats risk-threshold" — is met
here, with the additional detail that *nothing beats doing nothing*.

This is not a null result about interventions in general. It is a result about blanket-rate
targeting with the features available: at a fixed ~15% budget, choosing *which* 15% by
repetition does not matter. Study A shows why that is plausible — 39 rescues and 56 harms across
396 branch points, very nearly cancelling. The upside exists; no rule I can build here finds it
reliably.

## 4. What would I change with twice the data?

**Change the design before buying more rows.** Two changes, in priority order:

- **Raise or remove the 2-intervention cap, or trigger decision points adaptively.** 81.7% of
  collected rows are unusable, and the cap binds *early*, so late and high-stall states are
  rarely randomized — exactly the cell H3 asks about. Triggering a decision point on a condition
  (3 repeats with no score change, say) instead of every third step would put the randomization
  where the question is. This is the single highest-leverage change available.
- **More seeds per task.** the excursion model measured 19 of 67 tasks (28%) flipping outcome between runs with
  identical code. Run-level labels are that noisy, which caps how much any amount of row-level
  data can tell us.

Only after those would more runs help. Doubling 199 runs to 400 shrinks the gap SE vs never by
√2, from about 0.014 to 0.010. That brings the minimum detectable gap from 4.0 to about 2.8
points, which only just reaches Study A's measured 2.5–3 point effects.

## 5. One number for the report, and its caveat

**At a matched ~15% intervention rate and ~144k mean tokens, uplift-greedy scores 0.379 and
risk-threshold 0.381, against 0.383 for never intervening. The uplift-vs-risk gap is −0.002
(95% CI −0.007 to +0.002), so H4 is not supported on Study B.**

Caveat: "not supported" here means *not resolvable at this sample size*, not *refuted*. A
run-clustered bootstrap over the 199 runs (1,000 resamples, computed in the notebook) puts the
SD of the uplift-vs-never gap at 0.014, so the minimum detectable gap at 80% power is
**4.0 points** (0.0396). Study A's measured
per-arm effects are 2.5–3 points. The experiment is therefore underpowered for the effect it is
looking for by about **1.5×**, which should be stated plainly in the report rather than presented
as evidence that selective intervention does not work.

The gap intervals are tabled at the top of this file. Note the uplift-vs-risk interval is much
tighter than the uplift-vs-never one: the two targeting
policies select overlapping states, so their difference is estimated on nearly the same rows and
the common variance cancels. That tightness is not extra information about intervening — it means
the two rules are close to the same rule.
