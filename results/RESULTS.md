# Results — Selective Intervention for AI Agents

Rendered by `scripts/render_results.py` from the rows the six training notebooks submitted. Every number traces to a member, a model and a git commit; nothing here is recomputed from raw data.

## The headline: H4

A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the same token budget. (Doubly robust off-policy evaluation.)

_Not yet answerable: no policy has been submitted with a doubly robust value._

## Policy leaderboard

Doubly robust policy value at a matched token budget, with rescue and harm rates.

_No entries yet._

## Estimator leaderboard

How well each model estimates the *benefit* of intervening. Qini is the H2 metric: a constant-effect model can have low error and still be useless for targeting, because it cannot rank.

_No entries yet._

## Supporting hypotheses

### H1

A risk-threshold supervisor helps less than expected because it also harms runs that would have succeeded. (Study A: rescue and harm rates.)

_Awaiting a policy entry carrying rescue and harm rates._

### H2

Effects vary by state, and models estimate them better than a constant-effect baseline. (Qini/AUUC, error vs the ground-truth slice.)

0 of 0 submitted estimators beat the constant-effect baseline on Qini.

### H3

Interventions help more after looping or stalling than very early in a run. (Study B: excursion effects.)

_Awaiting the Study B excursion-effect entry._

---

Submissions: 0 estimator, 0 policy. Source: `/Users/om/Desktop/selective_intervention/DSU-F2026-Selective-Intervention-AI-Agents/results/leaderboard`.
