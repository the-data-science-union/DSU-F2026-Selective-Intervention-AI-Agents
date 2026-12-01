# Results — Selective Intervention for AI Agents

Rendered by `scripts/render_results.py` from the rows the six training notebooks submitted. Every number traces to a member, a model and a git commit; nothing here is recomputed from raw data.

## The headline: H4

A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the same token budget. (Doubly robust off-policy evaluation.)

_Incomplete: still missing risk-threshold._

## Submission progress

**3 of 6** training notebooks have landed a leaderboard row. This file is regenerated automatically on every push to `main`, so it is current as of the last merge.

| Member | Study | Expected row | Status |
|---|---|---|---|
| ved | study-a | lightgbm-risk (estimator) | not yet |
| sahil | study-a | x-learner (estimator) | not yet |
| om | study-a | tarnet (estimator) | submitted |
| mili | study-b | excursion-glm (estimator) | submitted |
| shravani | study-b | risk-threshold (policy) | not yet |
| om | study-b | uplift-greedy (policy) | submitted |

## Policy leaderboard

Doubly robust policy value at a matched token budget, with rescue and harm rates.

| Policy | By | Study | DR value | SE | Mean tokens | Interv. rate | Rescue | Harm | n |
|---|---|---|---|---|---|---|---|---|---|
| uplift-greedy | om | study-b | 0.379 | 0.046 | 143,928 | 15.7% | — | — | 2,319 |

## Estimator leaderboard

How well each model estimates the *benefit* of intervening. Qini is the H2 metric: a constant-effect model can have low error and still be useless for targeting, because it cannot rank.

| Model | By | Family | Study | Qini | Qini (const.) | PEHE | MAE τ | Calib. slope | Train s | n train |
|---|---|---|---|---|---|---|---|---|---|---|
| excursion-glm-ipw | mili | excursion | study-b | 0.107 | 0.038 | — | — | — | 0.003 | 2,319 |
| tarnet | om | neural | study-a | 0.025 | 0 | — | — | — | 1.560 | 316 |

## Supporting hypotheses

### H1

A risk-threshold supervisor helps less than expected because it also harms runs that would have succeeded. (Study A: rescue and harm rates.)

_Awaiting a policy entry carrying rescue and harm rates._

### H2

Effects vary by state, and models estimate them better than a constant-effect baseline. (Qini/AUUC, error vs the ground-truth slice.)

| Model | By | Lift | 95% CI | Verdict |
|---|---|---|---|---|
| excursion-glm-ipw | mili | 0.107 | [-0.037, 0.192] | inside the noise |
| tarnet | om | 0.025 | [-0.051, 0.096] | inside the noise |

**Does not support H2**: none of 2 tested estimators has a lift whose interval excludes zero. Preregistered as reported *underpowered*, not as absence of heterogeneity.

### H3

Interventions help more after looping or stalling than very early in a run. (Study B: excursion effects.)

| Model | By | Finding |
|---|---|---|
| excursion-glm-ipw | mili | H3 not supported: treated x stall -0.22 log-odds/SD (z=-1.60), sign opposite to H3 as in Study A; top-20% lift +0.069 has a run-bootstrap CI -0.037 to +0.192 and fades at top 30/50%, so ranking ability is not established. |

---

Submissions: 2 estimator, 1 policy. Source: `/home/runner/work/DSU-F2026-Selective-Intervention-AI-Agents/DSU-F2026-Selective-Intervention-AI-Agents/results/leaderboard`.
