# P5 · Analysis & critic baseline

## What this pod owns
Rule-based failure detectors, the LLM-critic baseline, policy-tree interpretation, figures, and
the report.

## Mini-study
*Does the LLM critic know when to step in?* Critic decisions vs. measured benefit.

## Promotes into
`src/si/analysis/`, `src/si/agent/` (the LLM critic)

## Where it runs
Colab for critic prototyping (a small model); laptop for analysis. The final critic runs happen
on the GPU box via the lead. Data rungs 2-4 and the replay cache (see
[SETUP.md](../../SETUP.md)).

## Reading path
Who&When → Why Do Multi-Agent LLM Systems Fail? → The Intervention Paradox, critic section
(links in [guide/project-overview.md](../../guide/project-overview.md)).

## First-week tasks
- Finish setup and the smoke tests.
- Start the reading path above.
