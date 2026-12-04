# Results — Selective Intervention for AI Agents

Rendered by `scripts/render_results.py` from the rows the six training notebooks submitted. Every number traces to a member, a model and a git commit; nothing here is recomputed from raw data.

## The headline: H4

A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the same token budget. (Doubly robust off-policy evaluation.)

**uplift-greedy** scores 0.379 against **risk-threshold** at 0.381 — a gap of -0.002 (paired run-bootstrap 95% CI [-0.007, 0.002]). This **does not support H4** (the paired interval includes zero).

Token budgets: 143,928 vs 143,718. H4 is defined at a *matched* budget, so a gap achieved by spending more is not a win.

## Submission progress

**5 of 6** training notebooks have landed a row from the member who owns them, and **1** carry a *lead stand-in*: the lead ran that notebook so the report is complete before the deadline. A stand-in is the lead's run, not that member's result; if they submit their own, both rows appear and can be compared. This file is regenerated automatically on every push to `main`, so it is current as of the last merge.

| Member | Study | Expected row | Status |
|---|---|---|---|
| ved | study-a | lightgbm-risk (estimator) | submitted |
| sahil | study-a | x-learner (estimator) | submitted |
| om | study-a | tarnet (estimator) | submitted |
| mili | study-b | excursion-glm (estimator) | submitted |
| shravani | study-b | risk-threshold (policy) | lead stand-in |
| om | study-b | uplift-greedy (policy) | submitted |

## Policy leaderboard

Doubly robust policy value at a matched token budget, with rescue and harm rates.

| Policy | By | Study | DR value | SE | Mean tokens | Interv. rate | Rescue | Harm | n |
|---|---|---|---|---|---|---|---|---|---|
| risk-threshold | om-for-shravani | study-b | 0.381 | 0.046 | 143,718 | 15.0% | — | — | 2,319 |
| uplift-greedy | om | study-b | 0.379 | 0.046 | 143,928 | 15.7% | — | — | 2,319 |

## Estimator leaderboard

How well each model estimates the *benefit* of intervening. Qini is the H2 metric: a constant-effect model can have low error and still be useless for targeting, because it cannot rank.

| Model | By | Family | Study | Lift | 95% CI | PEHE | MAE τ | Calib. slope | Train s | n train |
|---|---|---|---|---|---|---|---|---|---|---|
| excursion-glm-ipw | mili | excursion | study-b | 0.107 | [-0.037, 0.192] | — | — | — | 0.003 | 2,319 |
| tarnet | om | neural | study-a | 0.025 | [-0.051, 0.096] | — | — | — | 1.560 | 316 |
| x-learner | sahil | meta-learner | study-a | 0.015 | [-0.053, 0.083] | — | — | — | 6.400 | 316 |
| lightgbm-risk | om-for-ved | risk | study-a | -0.056 | [-0.129, 0.010] | — | — | — | — | 316 |
| lightgbm-risk | ved | risk | study-a | -0.056 | [-0.129, 0.010] | — | — | — | — | 316 |

## Supporting hypotheses

### H1

A risk-threshold supervisor helps less than expected because it also harms runs that would have succeeded. (Study A: rescue and harm rates.)

From Study A's 396 paired branch points: T0 succeeded at 181 and failed at 215.

| Arm | Rescues | Harms | Net |
|---|---|---|---|
| T1 reflect | 28 (13.0% of T0 failures) | 38 (21.0% of T0 successes) | -10 |
| T2 rollback | 29 (13.5% of T0 failures) | 41 (22.7% of T0 successes) | -12 |

**Supports H1**: for each arm, intervening breaks more would-have-succeeded runs than it saves would-have-failed ones. Across either arm, 39 branch points were rescued and 56 harmed. The preregistered falsifier -- no harm among would-have-succeeded runs -- is not met.

### H2

Effects vary by state, and models estimate them better than a constant-effect baseline. (Qini/AUUC, error vs the ground-truth slice.)

| Model | By | Lift | 95% CI | Verdict |
|---|---|---|---|---|
| excursion-glm-ipw | mili | 0.107 | [-0.037, 0.192] | inside the noise |
| tarnet | om | 0.025 | [-0.051, 0.096] | inside the noise |
| x-learner | sahil | 0.015 | [-0.053, 0.083] | inside the noise |
| lightgbm-risk | om-for-ved | -0.056 | [-0.129, 0.010] | inside the noise |
| lightgbm-risk | ved | -0.056 | [-0.129, 0.010] | inside the noise |

**Does not support H2**: none of 5 tested estimators has a lift whose interval excludes zero. Preregistered as reported *underpowered*, not as absence of heterogeneity.

### Ground truth

40 held-out states replayed **5 seeds per arm**, so the observed difference at a state *is* its effect. 600 continuations, $2.47.

| Arm | Won | Rate |
|---|---|---|
| T0 continue | 78 / 200 | 39.0% |
| T1 reflect | 63 / 200 | 31.5% |
| T2 rollback | 66 / 200 | 33.0% |

| | mean | sd | distinct | range | interior |
|---|---|---|---|---|---|
| tau_T1 | -0.0750 | 0.2426 | 12 | [-0.80, +0.40] | 17 / 40 |
| tau_T2 | -0.0600 | 0.2610 | 13 | [-0.80, +0.60] | 24 / 40 |

"Interior" means a tau strictly between −1 and +1 — a value Study A **cannot** produce, because one seed per (state, arm) makes every tau there a single coin flip in {−1, 0, +1}. Those values are the information this slice adds.

**Two limits, stated before anyone leans on them.** At 5 seeds the per-state SD is ~0.31, so this is an *aggregate* known-answer check, not a precise per-state ground truth. And only **27 of 40** states can discriminate between estimators: 13 are degenerate (every arm, every seed identical, so their true tau is 0 by construction and every model scores the same) — 3 where every arm always won, 10 where every arm always lost.

#### Cross-design check

Study A takes one seed per (state, arm) over 396 branch points; the slice takes several over 40 held-out states. They share no states, so this is a replication, not a re-read of the same rows.

| | Study A | ground truth | GT 95% CI | agrees |
|---|---|---|---|---|
| tau_T1 | -0.0253 | -0.0750 | [-0.150, +0.000] | yes |
| tau_T2 | -0.0303 | -0.0600 | [-0.141, +0.021] | yes |

Study A's estimate falls inside the ground-truth interval for both arms. Two designs with different state selection, seed structure and sample size agree on **sign and magnitude**, and both say the same thing: *no blanket intervention policy helps.* That is the robustness result for H1, and it is the conclusion the collection phase of this project arrives at.

It is also the premise of the modelling phase. A near-zero *average* effect with real per-state spread (see the sd column above) is exactly the regime where selective intervention can pay off and a blanket rule cannot — which is what H2–H4 test.

### H3

Interventions help more after looping or stalling than very early in a run. (Study B: excursion effects.)

| Model | By | Finding |
|---|---|---|
| excursion-glm-ipw | mili | H3 not supported: treated x stall -0.22 log-odds/SD (z=-1.60), sign opposite to H3 as in Study A; top-20% lift +0.069 has a run-bootstrap CI -0.037 to +0.192 and fades at top 30/50%, so ranking ability is not established. |

---

Submissions: 5 estimator, 2 policy. Source: `results/leaderboard`.
