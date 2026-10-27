# Preregistration (DRAFT: to be finalized and merged in Week 3)

This is a lightweight preregistration, written before the main runs. Negative results are reported as findings. Open items stay marked **TBD** until decided; do not fill them in with guesses.

## Hypotheses

- **H1.** A risk-threshold supervisor helps less than expected because it also harms runs that would have succeeded. *Evidence: Study A, rescue/harm.*
- **H2.** Effects vary by state, and models estimate them better than a constant-effect baseline. *Evidence: ground-truth subset, Qini.*
- **H3.** Interventions help more after looping or stalling than very early in a run. *Evidence: Study B, excursion effects.*
- **H4.** A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the same token budget. *Evidence: doubly robust off-policy evaluation.*

## Primary metrics

TBD. Candidates from the plan: ATE per intervention with task-clustered confidence intervals; rescue rate and harm rate; error against ground truth and calibration by decile; Qini / AUUC; excursion-effect coefficients; policy value at matched tokens (doubly robust off-policy evaluation).

## Fixed design choices

| Item | Value |
|---|---|
| Environment | TBD (generated TextWorld; ALFWorld fallback), fixed at the Week 3 check-in |
| Backbone model | TBD (candidate: Qwen3.5-9B) |
| Thinking mode | TBD (on or off; changes success rates and token budgets) |
| Intervention arms | T0, T1, T2; T3 decided at the Week 4 check-in |
| Target baseline success | 40-70% |

## Data and splits

TBD. Study A, the ground-truth subset and Study B use separate tasks; the train/test split is by task. Final numbers only come from `frozen` dataset versions.

## Stopping rule

TBD.

## Analysis plan

TBD. Standard errors are clustered by task; bootstrap intervals resample tasks; off-policy evaluation includes overlap checks.
